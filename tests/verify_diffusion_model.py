"""Checks for the Fast T2T reimplementation (diffusion/model.py, diffusion/fast_t2t.py), including the toy learning
check required before training on real labels.

Toy problem: 20 jobs, 5 sites; job size (job feature), site capacity (site feature), per-edge cost (edge feature).
Label: jobs in index order (job feature = position) each go to the cheapest site that still has capacity. The
cheapest-site-per-job rule (no capacity reasoning) is the trivial baseline; the model must beat it clearly.

    python tests/verify_diffusion_model.py          # ~5-10 min on one CPU
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.fast_t2t import BernoulliDiffusion, consistency_loss, guided_rewrite, infer  # noqa: E402
from diffusion.model import EdgeDiffusionGNN, batch_graphs, edge_labels  # noqa: E402

RESULTS = []
J, N = 20, 5


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def toy_instance(rng):
    size = rng.uniform(0.5, 1.5, J)
    cap = rng.uniform(3.0, 6.0, N)
    cost = rng.uniform(0, 1, (J, N))
    left, route = cap.copy(), np.zeros(J, dtype=np.int64)
    for j in range(J):
        ok = np.flatnonzero(left >= size[j])
        i = int(ok[np.argmin(cost[j, ok])]) if len(ok) else int(np.argmax(left))
        route[j], left[i] = i, left[i] - size[j]
    jj, ii = np.meshgrid(np.arange(J), np.arange(N), indexing='ij')
    edge_index = np.stack([jj.ravel(), ii.ravel()])
    inst = {'job_feat': np.column_stack([size, np.arange(J) / J, np.zeros((J, 4))]).astype(np.float32),
            'site_feat': np.column_stack([cap / 6.0, np.zeros((N, 5))]).astype(np.float32),
            'edge_feat': np.column_stack([cost.ravel(), np.zeros((J * N, 5))]).astype(np.float32),
            'edge_index': edge_index}
    return inst, route, cost.argmin(axis=1)


def accuracy(p, insts, routes, slices):
    acc = []
    for x, r, (a, b) in zip(insts, routes, slices):
        s = np.full((J, N), -np.inf)
        s[x['edge_index'][0], x['edge_index'][1]] = p[a:b].numpy()
        acc.append(np.mean(s.argmax(1) == r))
    return float(np.mean(acc))


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train = [toy_instance(rng) for _ in range(2000)]
    test = [toy_instance(rng) for _ in range(200)]
    model = EdgeDiffusionGNN(6, 6, 6, hidden=64, layers=6)
    diff = BernoulliDiffusion()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4 * 4, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(0)

    # determinism and shapes
    gt, sl = batch_graphs([x for x, _, _ in test[:4]])
    p1, p2 = infer(model, diff, gt, 1, seed=3), infer(model, diff, gt, 1, seed=3)
    check('inference: deterministic given the seed, one probability per edge', torch.equal(p1, p2) and p1.shape[0] == 4 * J * N)

    insts, routes, triv = zip(*test)
    gtest, sltest = batch_graphs(list(insts))
    base = float(np.mean([np.mean(t == r) for t, r in zip(triv, routes)]))
    losses, t0 = [], time.time()
    steps, bs = 1500, 32
    for it in range(steps):
        idx = rng.choice(len(train), bs, replace=False)
        g, sl = batch_graphs([train[k][0] for k in idx])
        x0 = torch.cat([edge_labels(train[k][0], train[k][1]) for k in idx])
        loss = consistency_loss(model, diff, g, x0, gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if (it + 1) % 300 == 0:
            model.eval()
            acc1 = accuracy(infer(model, diff, gtest, 1, seed=1), insts, routes, sltest)
            model.train()
            print(f'  step {it + 1}: loss {np.mean(losses[-300:]):.4f}, test accuracy (1 step) {acc1:.3f}, '
                  f'{time.time() - t0:.0f}s', flush=True)
    model.eval()
    acc1 = accuracy(infer(model, diff, gtest, 1, seed=1), insts, routes, sltest)
    acc2 = accuracy(infer(model, diff, gtest, 2, seed=1), insts, routes, sltest)
    check('toy: training loss decreases', np.mean(losses[-100:]) < 0.5 * np.mean(losses[:100]),
          f'{np.mean(losses[:100]):.3f} -> {np.mean(losses[-100:]):.3f}')
    check('toy: learns the capacity-coupled rule (beats cheapest-site baseline by > 5 points)',
          max(acc1, acc2) > base + 0.05, f'1 step {acc1:.3f}, 2 steps {acc2:.3f}, cheapest-site baseline {base:.3f}, '
                                          f'chance {1 / N:.2f}')
    # guided rewrite: runs, finite, keeps a valid heatmap
    x0 = torch.cat([edge_labels(x, r) for x, r in zip(insts[:4], routes[:4])])
    g4, _ = batch_graphs(list(insts[:4]))
    pr = guided_rewrite(model, diff, g4, x0, seed=0)
    check('guided rewrite: finite probabilities per edge', bool(torch.isfinite(pr).all()) and pr.shape == x0.shape)
    print(f'{sum(RESULTS)}/{len(RESULTS)} checks passed')
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == '__main__':
    main()
