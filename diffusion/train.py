"""Supervised pre-training of the Fast T2T router on B1 labels (Phase 4).

Data: label files of diffusion/labels.py (<root>/<scenario>/*.npz). Epochs where B1 fell back to merit (b1_fallback)
are dropped. Split by episode (whole files): ceil(--val_frac x episodes) of each scenario (lowest md5 of the file name) held out
for model selection; never the July-day test episodes (labels come only from diffusion/split.py training starts).
Targets: x0 = 1 on each job's B1 edge.

Also logged: label agreement (fraction of jobs decoded to B1's site) next to merit's agreement with B1, since the
replay check found the per-epoch evaluator only weakly related to real cost. Model selection is on DECODED COST: every --eval_every steps, the validation instances are decoded
(1 inference step, decode.py) and costed with the evaluator (--evaluator); the checkpoint with the lowest mean
(decoded - label) cost is kept as best.pt. Defaults follow Fast T2T / DIFUSCO (AdamW lr 2e-4, weight decay 1e-4,
cosine decay, hidden 256, 12 layers, T = 1000, alpha = 0.5); deviations are flags.

Outputs (--out): config.json (args, data files with sizes, git commit), metrics.jsonl, best.pt, last.pt.

    python -m diffusion.train --data results_cluv/diffusion/labels/v1 --out results_cluv/diffusion/models/sup_v1
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.decode import decode, scores_from_heatmap  # noqa: E402
from diffusion.evaluator import evaluate, evaluator_name  # noqa: E402
from diffusion.fast_t2t import BernoulliDiffusion, consistency_loss, infer  # noqa: E402
from diffusion.graph import EDGE_FEATS, JOB_FEATS, SITE_FEATS  # noqa: E402
from diffusion.labels import unpack  # noqa: E402
from diffusion.model import EdgeDiffusionGNN, batch_graphs, edge_labels  # noqa: E402


def load_split(root, scenarios, val_frac):
    train, val, files = [], [], []
    for sc in scenarios:
        fs = sorted(glob.glob(os.path.join(root, sc, '*.npz')),
                    key=lambda f: hashlib.md5(os.path.basename(f).encode()).hexdigest())
        n_val = int(np.ceil(val_frac * len(fs))) if fs else 0        # >= 1 validation episode per scenario
        for k, f in enumerate(fs):
            recs = [r for r in unpack(dict(np.load(f))) if not bool(r.get('b1_fallback', False))
                    and len(r['job_job_id']) > 0]
            (val if k < n_val else train).extend(recs)
            files.append({'file': os.path.relpath(f, root), 'instances': len(recs), 'val': k < n_val})
    return train, val, files


def evaluate_decoded(model, diff, val, device, evaluator, steps=1, bs=16):
    gaps, rel, vs_merit, agree, agree_merit = [], [], [], [], []
    model.eval()
    for k in range(0, len(val), bs):
        chunk = val[k:k + bs]
        g, sl = batch_graphs(chunk, device)
        p = infer(model, diff, g, steps, seed=0).cpu().numpy()
        for x, (a, b) in zip(chunk, sl):
            r = decode(x, scores_from_heatmap(x, p[a:b]))
            c = evaluate(x, r, evaluator)[0]
            lab = evaluate(x, x['b1_route'], evaluator)[0]
            mer = evaluate(x, x['merit_route'], evaluator)[0]
            agree.append(float(np.mean(r == x['b1_route'])))
            agree_merit.append(float(np.mean(x['merit_route'] == x['b1_route'])))
            gaps.append(c - lab)
            rel.append((c - lab) / lab)
            vs_merit.append(c - mer)
    model.train()
    return {'gap_kg': float(np.mean(gaps)), 'gap_rel': float(np.mean(rel)), 'vs_merit_kg': float(np.mean(vs_merit)),
            'better_than_label': float(np.mean(np.array(gaps) < -1e-9)),
            'better_than_merit': float(np.mean(np.array(vs_merit) < -1e-9)),
            'label_agreement': float(np.mean(agree)), 'merit_label_agreement': float(np.mean(agree_merit))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True)
    p.add_argument('--scenarios', nargs='+', default=['n5', 'v5eu', 'v4us', 'v5za'])
    p.add_argument('--out', required=True)
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--layers', type=int, default=12)
    p.add_argument('--agg', default='sum', choices=('sum', 'mean'), help="GNN aggregation (DIFUSCO: sum)")
    p.add_argument('--edge_kg', action='store_true', help='per-job kg edge features (capacity-invariant)')
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--batch', type=int, default=16, help='graphs per step (DIFUSCO TSP-500/1000 used 8)')
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--eval_every', type=int, default=1000)
    p.add_argument('--eval_max', type=int, default=400, help='validation instances decoded per evaluation')
    p.add_argument('--evaluator', default='edf', type=evaluator_name)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    train, val, files = load_split(args.data, args.scenarios, args.val_frac)
    val_eval = [val[k] for k in rng.permutation(len(val))[:args.eval_max]]
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    json.dump({'args': vars(args), 'commit': commit, 'n_train': len(train), 'n_val': len(val), 'files': files,
               'dims': [JOB_FEATS, SITE_FEATS, EDGE_FEATS], 'assumptions': 'see docs/diffusion_router.md'},
              open(os.path.join(args.out, 'config.json'), 'w'), indent=1)
    print(f'train {len(train)} instances, val {len(val)} (decoding {len(val_eval)} per evaluation), device '
          f'{args.device}', flush=True)
    model = EdgeDiffusionGNN(JOB_FEATS, SITE_FEATS, EDGE_FEATS, args.hidden, args.layers, agg=args.agg, edge_kg=args.edge_kg).to(args.device)
    diff = BernoulliDiffusion()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    gen = torch.Generator().manual_seed(args.seed)
    best, t0, losses = np.inf, time.time(), []
    log = open(os.path.join(args.out, 'metrics.jsonl'), 'a')
    for it in range(1, args.steps + 1):
        idx = rng.choice(len(train), args.batch, replace=False)
        batch = [train[k] for k in idx]
        g, _ = batch_graphs(batch, args.device)
        x0 = torch.cat([edge_labels(x, x['b1_route']) for x in batch]).to(args.device)
        loss = consistency_loss(model, diff, g, x0, gen)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss))
        if it % args.eval_every == 0 or it == args.steps:
            m = evaluate_decoded(model, diff, val_eval, args.device, args.evaluator)
            row = {'step': it, 'loss': float(np.mean(losses[-args.eval_every:])), 'lr': sched.get_last_lr()[0],
                   'seconds': time.time() - t0, **m}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(row, flush=True)
            torch.save(model.state_dict(), os.path.join(args.out, 'last.pt'))
            if m['gap_kg'] < best:
                best = m['gap_kg']
                torch.save(model.state_dict(), os.path.join(args.out, 'best.pt'))


if __name__ == '__main__':
    main()
