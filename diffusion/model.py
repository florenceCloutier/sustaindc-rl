"""Anisotropic GNN with edge gating (the DIFUSCO / T2T / Fast T2T backbone), reimplemented in plain PyTorch for the
job-site bipartite graph. Reference: DIFUSCO difusco/models/gnn_encoder.py (GNNLayer, GNNEncoder; MIT,
https://github.com/Edward-Sun/DIFUSCO), shared verbatim by T2T and Fast T2T (Thinklab-SJTU/T2TCO, Fast-T2T).

Layer (as GNNLayer, sparse mode, sum aggregation, layer norm) and encoder step (as GNNEncoder):
    e_hat = A h_i + B h_j + C e_ij,  gate = sigmoid(e_hat)
    h_upd = ReLU(Norm(U h_i + sum_j gate_ij * V h_j)),  e_upd = ReLU(Norm(e_hat)) + time_layer(t_emb)
    h <- h + h_upd,  e <- e + out_layer(e_upd)            (out_layer zero-initialized) Messages go
both ways along each job-site edge (the graph is undirected). Output: 2 logits per edge (Bernoulli x0 = 0 / 1).

Inputs (diffusion/graph.py): job features, site features, edge features, the noisy edge state x_t in {0, 1}, the
timestep t. Graphs are batched by concatenation (node offsets), so no PyTorch Geometric dependency.

Opt-in deviation (agg='mean'): neighbour messages averaged over the node's degree instead of summed, so a site's
input scale does not grow with the number of jobs routed per step (large fleets, top-k pruning concentrate edges).

Opt-in (edge_kg=True): edge features 3-5 (marginal CO2 now / at best start / their difference, per unit of site
load) are multiplied by feature 0 (the job's size at that site), i.e. the job's own kg rate, which does not scale
with the site's capacity. (The training fleets already mix 0.5 / 1 / 2 MW sites, so the default model sees capacity
variation too; this option was an ablation and did not help on the July-day episodes.)

Deviations from DIFUSCO, forced by the problem: two node types (separate input embeddings for jobs and sites);
input embeddings are linear on the graph.py features instead of TSP coordinate / distance sine embeddings; the noisy
edge value is fed as a feature next to the edge features (DIFUSCO embeds it with a scalar sine embedding and adds it).
"""
import math

import torch
import torch.nn as nn


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal timestep embedding (DIFUSCO's timestep_embedding), t: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1) if dim % 2 else emb


class GNNLayer(nn.Module):
    def __init__(self, hidden, agg='sum'):
        super().__init__()
        assert agg in ('sum', 'mean')
        self.agg = agg
        self.U, self.V = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.A, self.B, self.C = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.norm_h, self.norm_e = nn.LayerNorm(hidden), nn.LayerNorm(hidden)

    def forward(self, h, e, src, dst):
        """h (V, H) nodes, e (E, H) edges, src / dst (E,) node indices (job, site). Undirected: both directions.
        Returns the updates without the residual (DIFUSCO's mode='direct'; the encoder adds the residuals)."""
        Ah, Bh, Vh = self.A(h), self.B(h), self.V(h)
        e_new = self.C(e) + Ah[src] + Bh[dst]
        gate = torch.sigmoid(e_new)
        agg = torch.zeros_like(h)
        agg.index_add_(0, src, gate * Vh[dst])
        agg.index_add_(0, dst, gate * Vh[src])
        if self.agg == 'mean':          # degree-normalized (opt-in): node inputs independent of fleet / batch size
            deg = torch.zeros(h.shape[0], device=h.device).index_add_(0, src, torch.ones_like(src, dtype=h.dtype))
            deg.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
            agg = agg / deg.clamp_min(1.0)[:, None]
        return torch.relu(self.norm_h(self.U(h) + agg)), torch.relu(self.norm_e(e_new))


class EdgeDiffusionGNN(nn.Module):
    """f_theta(x_t, t, graph) -> (E, 2) logits of the clean edge state x0."""

    def __init__(self, job_dim, site_dim, edge_dim, hidden=256, layers=12, time_dim=None, agg='sum', edge_kg=False):
        super().__init__()
        self.hidden, self.n_layers, self.agg, self.edge_kg = hidden, layers, agg, bool(edge_kg)
        td = time_dim or hidden // 2
        self.job_in = nn.Sequential(nn.Linear(job_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.site_in = nn.Sequential(nn.Linear(site_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.edge_in = nn.Sequential(nn.Linear(edge_dim + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.time_embed = nn.Sequential(nn.Linear(hidden, td), nn.ReLU(), nn.Linear(td, td))
        self.layers = nn.ModuleList([GNNLayer(hidden, agg) for _ in range(layers)])
        self.time_layers = nn.ModuleList([nn.Sequential(nn.ReLU(), nn.Linear(td, hidden)) for _ in range(layers)])
        self.out_layers = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden))
                                         for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, 2))
        for m in self.out_layers:                         # zero-init residual outputs, as DIFUSCO's per-layer out MLP
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)

    def forward(self, g, x_t, t):
        """g: batched graph dict (see batch_graphs); x_t (E,) float in {0, 1}; t (B,) timesteps per graph."""
        h = torch.cat([self.job_in(g['job_feat']), self.site_in(g['site_feat'])], dim=0)[g['node_perm']]
        ef = g['edge_feat']
        if self.edge_kg:    # per-job kg (size x per-unit-load marginal CO2) instead of per unit load: capacity-invariant
            ef = torch.cat([ef[:, :3], ef[:, 3:6] * ef[:, :1]], dim=1)
        e = self.edge_in(torch.cat([ef, x_t[:, None].float()], dim=1))
        temb = self.time_embed(timestep_embedding(t, self.hidden))[g['edge_graph']]          # (E, td)
        for layer, tl, ol in zip(self.layers, self.time_layers, self.out_layers):
            h_upd, e_upd = layer(h, e, g['src'], g['dst'])
            e_upd = e_upd + tl(temb)                       # as GNNEncoder: time added to the edge update
            h, e = h + h_upd, e + ol(e_upd)                # residuals; per-layer out MLP on edges (zero-init)
        return self.head(e)


def batch_graphs(insts, device='cpu'):
    """List of instances (graph.py dicts) -> one batched graph. Nodes: all jobs of all graphs, then all sites; edges
    keep their graph's order. Returns tensors and the edge slices per graph."""
    jf, sf, ef, src, dst, eg, slices = [], [], [], [], [], [], []
    J_tot = sum(int(x['job_feat'].shape[0]) for x in insts)
    j0 = s0 = e0 = 0
    for b, x in enumerate(insts):
        J, N = x['job_feat'].shape[0], x['site_feat'].shape[0]
        jj, ii = x['edge_index']
        jf.append(torch.as_tensor(x['job_feat']))
        sf.append(torch.as_tensor(x['site_feat']))
        ef.append(torch.as_tensor(x['edge_feat']))
        src.append(torch.as_tensor(jj) + j0)
        dst.append(torch.as_tensor(ii) + J_tot + s0)
        eg.append(torch.full((len(jj),), b, dtype=torch.long))
        slices.append((e0, e0 + len(jj)))
        j0, s0, e0 = j0 + J, s0 + N, e0 + len(jj)
    V = j0 + s0
    g = {'job_feat': torch.cat(jf).float(), 'site_feat': torch.cat(sf).float(), 'edge_feat': torch.cat(ef).float(),
         'src': torch.cat(src).long(), 'dst': torch.cat(dst).long(), 'edge_graph': torch.cat(eg),
         'node_perm': torch.arange(V)}
    return {k: v.to(device) for k, v in g.items()}, slices


def edge_labels(inst, route):
    """x0 (E,) in {0, 1}: 1 on the edge (job, its routed site). A route to a non-candidate site has no edge (0 row)."""
    jj, ii = inst['edge_index']
    return (torch.as_tensor(route)[torch.as_tensor(jj)] == torch.as_tensor(ii)).float()
