"""Fast T2T on the job-site graph: consistency-trained Bernoulli edge diffusion, 1-2 step inference, cost-guided
rewrite. Reimplemented in plain PyTorch from Fast T2T (Li et al., NeurIPS 2024; https://github.com/Thinklab-SJTU/
Fast-T2T, MIT: diffusion/consistency/{meta,tsp,mis}.py, diffusion/utils/diffusion_schedulers.py) and DIFUSCO's
categorical diffusion (https://github.com/Edward-Sun/DIFUSCO, MIT).

    forward process   each edge state x in {0, 1}, Q_t = [[1 - b_t, b_t], [b_t, 1 - b_t]], b_t linear 1e-4 .. 0.02,
                      T = 1000 (DIFUSCO's categorical defaults); q(x_t | x0) = x0 Qbar_t
    consistency loss  t ~ U{1..T}, t2 = floor(alpha t) (alpha = 0.5, clamped >= 1); x_t, x_t2 ~ q(. | x0);
                      L = CE(f(x_t, t), x0) + CE(f(x_t2, t2), x0)   (Fast T2T's 'truncate' boundary: c_out = 1 for
                      t > 0, so the network predicts x0 directly from any noise level)
    inference         x_T ~ Bern(0.5); steps at t_k = T (k / S) for k = S .. 1: p = f(x_t, t_k); unless last, x0_hat
                      ~ Bern(p), x_{t_{k-1}} ~ q(. | x0_hat). Heatmap = p of the last step. Decoding: decode.py.
    guided rewrite    (Fast T2T's gradient search) from a decoded solution x0*: x_tr ~ q(. | x0*) at
                      t_r = rewrite_ratio T (0.2), as one-hot; loss = c1 CE(f(x_tr), x0*) + c2 cost(p), with the
                      differentiable cost the expected marginal CO2 of the routing (per job, p normalized over its
                      edges, times the edge's estimated marginal CO2 x the job's work; graph.py edge features: the
                      problem's analogue of the TSP distance term); x_tr' ~ x_tr * exp(-grad) (row-normalized), then
                      one more f(x_tr', t_r). c1 = c2 = 50 (Fast T2T TSP defaults).
Deterministic given a seed (all sampling uses an explicit torch.Generator).
"""
import numpy as np
import torch
import torch.nn.functional as F

T_DEFAULT, ALPHA, REWRITE_RATIO, C1, C2 = 1000, 0.5, 0.2, 50.0, 50.0


class BernoulliDiffusion:
    def __init__(self, T=T_DEFAULT, beta_start=1e-4, beta_end=0.02):
        self.T = int(T)
        b = np.linspace(beta_start, beta_end, self.T)
        Q = np.stack([np.array([[1 - x, x], [x, 1 - x]]) for x in b])
        Qbar = [np.eye(2)]
        for q in Q:
            Qbar.append(Qbar[-1] @ q)
        self.Qbar = torch.tensor(np.stack(Qbar), dtype=torch.float32)          # (T + 1, 2, 2), Qbar[0] = I

    def p1(self, x0, t):
        """P(x_t = 1 | x0) per edge; x0 (E,) in [0, 1] (soft allowed), t (E,) long."""
        Qb = self.Qbar.to(x0.device)[t]                                        # (E, 2, 2)
        return (1 - x0) * Qb[:, 0, 1] + x0 * Qb[:, 1, 1]

    def sample(self, x0, t, gen):
        """x_t ~ q(. | x0), drawn with a CPU generator (reproducible on any device) and returned on x0's device."""
        return torch.bernoulli(self.p1(x0.cpu(), t.cpu()), generator=gen).to(x0.device)


def consistency_loss(model, diff, g, x0, gen, alpha=ALPHA):
    """Fast T2T's two-level consistency loss on a batch (per-graph t)."""
    B = int(g['edge_graph'].max()) + 1
    t = torch.randint(1, diff.T + 1, (B,), generator=gen).to(x0.device)          # CPU generator, then device
    t2 = torch.clamp((alpha * t.float()).long(), min=1)
    te, t2e = t[g['edge_graph']], t2[g['edge_graph']]
    x_t, x_t2 = diff.sample(x0, te, gen), diff.sample(x0, t2e, gen)
    y = x0.long()
    return F.cross_entropy(model(g, x_t, t), y) + F.cross_entropy(model(g, x_t2, t2), y)


@torch.no_grad()
def infer(model, diff, g, steps=1, seed=0):
    """Heatmap (E,) = P(x0 = 1) after `steps` consistency steps from pure noise."""
    gen = torch.Generator().manual_seed(seed)
    E = g['edge_feat'].shape[0]
    B = int(g['edge_graph'].max()) + 1
    x = torch.bernoulli(torch.full((E,), 0.5), generator=gen).to(g['edge_feat'].device)
    ts = [int(round(diff.T * k / steps)) for k in range(steps, 0, -1)]
    p = None
    for i, tk in enumerate(ts):
        tb = torch.full((B,), tk, dtype=torch.long, device=x.device)
        p = torch.softmax(model(g, x, tb), dim=-1)[:, 1]
        if i + 1 < len(ts):
            x0_hat = torch.bernoulli(p.cpu(), generator=gen).to(x.device)
            x = diff.sample(x0_hat.cpu(), torch.full((E,), ts[i + 1], dtype=torch.long), gen).to(x.device)
    return p


def edge_cost(g):
    """Differentiable surrogate cost per edge (kg): estimated marginal CO2 at the job's best start (graph.py edge
    feature 4, kg per unit work x 10) x the job's work at that site (size = feature 0 / 20, duration = job feature 1
    x 26 steps)."""
    size = g['edge_feat'][:, 0] / 20.0
    dur = g['job_feat'][:, 1][g['src']] * 26.0
    return g['edge_feat'][:, 4] / 10.0 * size * dur


def expected_cost(g, p):
    """Expected surrogate cost: per job, p normalized over its edges."""
    J = g['job_feat'].shape[0]
    tot = torch.zeros(J, device=p.device).index_add_(0, g['src'], p) + 1e-9
    return torch.sum(p / tot[g['src']] * edge_cost(g))


def guided_rewrite(model, diff, g, x0_sol, seed=0, ratio=REWRITE_RATIO, c1=C1, c2=C2):
    """One gradient-guided rewrite of a decoded solution x0_sol (E,) -> new heatmap (E,)."""
    gen = torch.Generator().manual_seed(seed)
    E = x0_sol.shape[0]
    B = int(g['edge_graph'].max()) + 1
    tr = max(int(ratio * diff.T), 1)
    xt = diff.sample(x0_sol.cpu(), torch.full((E,), tr, dtype=torch.long), gen).to(x0_sol.device)
    onehot = torch.stack([1 - xt, xt], dim=1).requires_grad_(True)
    tb = torch.full((B,), tr, dtype=torch.long, device=xt.device)
    logits = model(g, onehot[:, 1], tb)
    p = torch.softmax(logits, dim=-1)[:, 1]
    loss = c1 * F.cross_entropy(logits, x0_sol.long()) + c2 * expected_cost(g, p)
    grad, = torch.autograd.grad(loss, onehot)
    w = onehot.detach() * torch.exp(-grad)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    x_new = torch.bernoulli(w[:, 1].cpu(), generator=gen).to(xt.device)
    with torch.no_grad():
        return torch.softmax(model(g, x_new, tb), dim=-1)[:, 1]
