"""CADO fine-tuning of the supervised Fast T2T router (Phase 5). Reimplemented from the paper (Song et al., "CADO: From
Imitation to Cost Minimization for Heatmap-based Solvers in Combinatorial Optimization", TMLR 2026, arXiv
2602.08210; no code released).

    MDP           state (graph, t, x_t); action x_{t_next}: the sampled clean edge states of each consistency step
                  (Fast T2T inference with --steps 1 or 2; between steps the environment re-noises the sample, as at
                  test time); deterministic transitions; x_T ~ Bern(0.5)
    reward        terminal only: Label-Centered Reward R = -(cost(decode(x_0)) - label cost), cost = the evaluator
                  (evaluator.py, --evaluator) on the instance, label cost = the same evaluator on B1's routing;
                  normalized over the batch (mean 0, std 1; the task asked for batch normalization)
    update        REINFORCE: loss = -mean_b R_b * sum_steps sum_edges log p(action), Adam lr 1e-5
    Hybrid FT     LoRA (rank 2, alpha 4) on the input embeddings and the first L-1 GNN layers (their linear maps);
                  full fine-tuning of the last GNN layer (with its time and out layers) and the output head; the rest
                  frozen. Assumptions (unstated in CADO): alpha = 2 x rank, Adam.
    decoding      the test-time decoder (decode.py) on scores = sampled x_0 + 1e-3 p (the sample decides, the
                  heatmap breaks ties among sampled / unsampled edges), so a deterministic heatmap decodes as at test

Outputs: config.json, metrics.jsonl, best.pt (lowest validation decoded cost - label cost, deterministic inference),
last.pt.

    python -m diffusion.cado --init results_cluv/diffusion/models/sup_v1 --data results_cluv/diffusion/labels/v1 \
        --out results_cluv/diffusion/models/cado_v1
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.decode import decode, scores_from_heatmap  # noqa: E402
from diffusion.evaluator import evaluate, evaluator_name  # noqa: E402
from diffusion.fast_t2t import BernoulliDiffusion, infer  # noqa: E402
from diffusion.model import batch_graphs  # noqa: E402
from diffusion.policy import load_model  # noqa: E402
from diffusion.train import load_split  # noqa: E402


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) B A x, W and b frozen; A ~ Kaiming, B = 0 (LoRA's initialization)."""

    def __init__(self, base, rank=2, alpha=4.0):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.t() @ self.B.t())


def lora_wrap(module, rank, alpha):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank, alpha))
        else:
            lora_wrap(child, rank, alpha)


def hybrid_finetune(model, rank=2, alpha=4.0):
    """Freeze everything; LoRA on the input embeddings + time embedding + GNN layers 0..L-2 (and their time / out
    layers); full fine-tuning of the last GNN layer, its time / out layers and the head."""
    for p in model.parameters():
        p.requires_grad_(False)
    for m in (model.job_in, model.site_in, model.edge_in, model.time_embed):
        lora_wrap(m, rank, alpha)
    L = len(model.layers)
    for k in range(L - 1):
        for m in (model.layers[k], model.time_layers[k], model.out_layers[k]):
            lora_wrap(m, rank, alpha)
    for m in (model.layers[L - 1], model.time_layers[L - 1], model.out_layers[L - 1], model.head):
        for p in m.parameters():
            p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def plain_state(model):
    """State dict with every LoRA merged into its base layer (W + scale B A), loadable by policy.load_model."""
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith('.A') or k.endswith('.B'):
            continue
        sd[k.replace('.base.', '.')] = v.clone()
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            sd[f'{name}.weight'] = (mod.base.weight + mod.scale * mod.B @ mod.A).detach().clone()
    return sd


def rollout(model, diff, g, steps, gen):
    """Sampled trajectory: per step the action x0 ~ Bern(p); returns final x0 sample, final p, sum of log-probs per
    graph (B,)."""
    E = g['edge_feat'].shape[0]
    B = int(g['edge_graph'].max()) + 1
    dev = g['edge_feat'].device
    x = torch.bernoulli(torch.full((E,), 0.5), generator=gen).to(dev)
    ts = [int(round(diff.T * k / steps)) for k in range(steps, 0, -1)]
    logp = torch.zeros(B, device=dev)
    for i, tk in enumerate(ts):
        tb = torch.full((B,), tk, dtype=torch.long, device=dev)
        p = torch.softmax(model(g, x, tb), dim=-1)[:, 1].clamp(1e-6, 1 - 1e-6)
        a = torch.bernoulli(p.detach().cpu(), generator=gen).to(dev)
        lp = a * torch.log(p) + (1 - a) * torch.log(1 - p)
        logp = logp.index_add(0, g['edge_graph'], lp)
        if i + 1 < len(ts):
            x = diff.sample(a.cpu(), torch.full((E,), ts[i + 1], dtype=torch.long), gen).to(dev)
    return a, p, logp


_SETS = {}          # instance lists shared with the scoring workers (set before the fork, read-only there)


def _cost(task):
    """(evaluator cost, route) of one instance: task = (set, index, evaluator, what), what = a stored route's key
    ('b1_route' / 'merit_route') or edge scores to decode."""
    name, idx, ev, what = task
    x = _SETS[name][idx]
    r = x[what] if isinstance(what, str) else decode(x, scores_from_heatmap(x, what))
    return evaluate(x, r, ev)[0], r


def validate(model, diff, mapper, val_label, val_merit, device, ev, steps=1, bs=16):
    """train.evaluate_decoded on _SETS['val'] with the decoding and costing spread over the workers; label and merit
    costs precomputed (they do not change). Same metrics."""
    val = _SETS['val']
    model.eval()
    tasks = []
    with torch.no_grad():
        for k in range(0, len(val), bs):
            g, sl = batch_graphs(val[k:k + bs], device)
            p = infer(model, diff, g, steps, seed=0).cpu().numpy()
            tasks += [('val', k + j, ev, p[a:b]) for j, (a, b) in enumerate(sl)]
    model.train()
    out = mapper(_cost, tasks)
    c = np.array([o[0] for o in out])
    lab, mer = np.asarray(val_label), np.asarray(val_merit)
    gaps = c - lab
    return {'gap_kg': float(np.mean(gaps)), 'gap_rel': float(np.mean(gaps / lab)), 'vs_merit_kg': float(np.mean(c - mer)),
            'better_than_label': float(np.mean(gaps < -1e-9)), 'better_than_merit': float(np.mean(c - mer < -1e-9)),
            'label_agreement': float(np.mean([np.mean(o[1] == x['b1_route']) for o, x in zip(out, val)])),
            'merit_label_agreement': float(np.mean([np.mean(x['merit_route'] == x['b1_route']) for x in val]))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--init', required=True, help='supervised run dir (diffusion/train.py)')
    p.add_argument('--data', required=True)
    p.add_argument('--scenarios', nargs='+', default=['n5', 'v5eu', 'v4us', 'v5za'])
    p.add_argument('--out', required=True)
    p.add_argument('--evaluator', default='edf', type=evaluator_name,
                   help='CADO reward / checkpoint cost: edf, greedy, priced (edf + capacity rent), priced_b<beta>')
    p.add_argument('--steps', type=int, default=1, help='consistency steps in the MDP (Fast T2T init: 1)')
    p.add_argument('--epochs', type=int, default=1500)
    p.add_argument('--samples_per_epoch', type=int, default=512)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--rank', type=int, default=2)
    p.add_argument('--alpha', type=float, default=None, help='LoRA alpha (default 2 x rank: assumption)')
    p.add_argument('--eval_every', type=int, default=25, help='epochs between validation decodes')
    p.add_argument('--eval_max', type=int, default=400)
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--workers', type=int, default=1,
                   help='processes for decoding + evaluator costs (the CPU bottleneck); results identical to 1')
    args = p.parse_args()
    args.alpha = args.alpha if args.alpha is not None else 2.0 * args.rank
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    train, val, files = load_split(args.data, args.scenarios, args.val_frac)
    val_eval = [val[k] for k in rng.permutation(len(val))[:args.eval_max]]
    _SETS.update(train=train, val=val_eval)
    pool = None
    if args.workers > 1:                              # fork before CUDA is initialized; workers only use numpy
        import multiprocessing as mp
        pool = mp.get_context('fork').Pool(args.workers)
    mapper = (lambda f, it: pool.map(f, it, chunksize=4)) if pool else (lambda f, it: list(map(f, it)))
    for x, (c, _) in zip(train, mapper(_cost, [('train', k, args.evaluator, 'b1_route') for k in range(len(train))])):
        x['_label_cost'] = c                          # label costs once (the LCR baseline)
    val_label = [c for c, _ in mapper(_cost, [('val', k, args.evaluator, 'b1_route') for k in range(len(val_eval))])]
    val_merit = [c for c, _ in mapper(_cost, [('val', k, args.evaluator, 'merit_route') for k in range(len(val_eval))])]
    model, cfg = load_model(args.init, args.device)
    params = hybrid_finetune(model, args.rank, args.alpha)
    model.to(args.device)                              # the new LoRA parameters are created on the CPU
    opt = torch.optim.Adam(params, lr=args.lr)
    diff = BernoulliDiffusion()
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    json.dump({'args': {'hidden': cfg['args']['hidden'], 'layers': cfg['args']['layers'], 'agg': cfg['args'].get('agg', 'sum'),
                         'edge_kg': cfg['args'].get('edge_kg', False), 'cado': vars(args)},
               'commit': commit, 'init_config': cfg, 'n_train': len(train), 'n_val': len(val),
               'trainable_params': int(sum(q.numel() for q in params)),
               'assumptions': {'lora_alpha': '2 x rank', 'optimizer': 'Adam', 'reward_normalization': 'batch z-score'}},
              open(os.path.join(args.out, 'config.json'), 'w'), indent=1)
    log = open(os.path.join(args.out, 'metrics.jsonl'), 'a')
    m0 = validate(model, diff, mapper, val_label, val_merit, args.device, args.evaluator, steps=args.steps)
    best = m0['gap_kg']
    log.write(json.dumps({'epoch': 0, **m0}) + '\n')
    print({'epoch': 0, **m0}, flush=True)
    torch.save(plain_state(model), os.path.join(args.out, 'best.pt'))
    t0 = time.time()
    model.train()
    for ep in range(1, args.epochs + 1):
        rewards = []
        for b0 in range(0, args.samples_per_epoch, args.batch):
            idx = rng.choice(len(train), args.batch, replace=False)
            batch = [train[k] for k in idx]
            g, sl = batch_graphs(batch, args.device)
            a, pfin, logp = rollout(model, diff, g, args.steps, gen)
            a_np, p_np = a.cpu().numpy(), pfin.detach().cpu().numpy()
            out = mapper(_cost, [('train', int(k), args.evaluator, a_np[s:e] + 1e-3 * p_np[s:e]) for k, (s, e) in zip(idx, sl)])
            R = np.array([-(c - x['_label_cost']) for (c, _), x in zip(out, batch)])
            rewards.append(R.mean())
            Rn = torch.tensor((R - R.mean()) / (R.std() + 1e-8), dtype=torch.float32, device=args.device)
            loss = -(Rn * logp).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        row = {'epoch': ep, 'reward_mean': float(np.mean(rewards)), 'seconds': time.time() - t0}
        if ep % args.eval_every == 0 or ep == args.epochs:
            m = validate(model, diff, mapper, val_label, val_merit, args.device, args.evaluator, steps=args.steps)
            row.update(m)
            torch.save(plain_state(model), os.path.join(args.out, 'last.pt'))
            if m['gap_kg'] < best:
                best = m['gap_kg']
                torch.save(plain_state(model), os.path.join(args.out, 'best.pt'))
            print(row, flush=True)
        log.write(json.dumps(row) + '\n')
        log.flush()


if __name__ == '__main__':
    main()
