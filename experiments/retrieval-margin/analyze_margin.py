"""Relate the retrieval margin to the reranking gain on validation set Z and simulate reranking policies; CPU only.

Inputs: margin_z.npz from measure_margin.py, and the saved MiniCPM-V-4.7-1B reranking of the FG-CLIP 2 top 10
(experiments/20261121_232836_rerank-minicpm-fgclip2/z4000/per_query.csv: rank of the correct image without
reranking and after reranking the first 3 / 5 candidates). Score of a prompt = (R@1 + NDCG@5) / 2 of its correct
image's rank, so a prompt's gain at depth d is score(rank after reranking d) - score(retrieval rank).

usage (repository root): python tmp/20261122_020649_margin-z/analyze_margin.py <margin_z.npz | margins.txt>
margins.txt: the margins in units of 1e-5, comma separated, one per prompt in id order (a text copy of the npz).
"""
import csv, math, sys

import numpy as np

rows = list(csv.DictReader(open("experiments/20261121_232836_rerank-minicpm-fgclip2/z4000/per_query.csv")))
N = len(rows)
score = lambda r: 0.0 if r <= 0 or r > 5 else ((1.0 if r == 1 else 0.0) + 1 / math.log2(r + 1)) / 2
s0 = np.array([score(int(r["retrieval_rank"])) for r in rows])
s3 = np.array([score(int(r["rerank_K3_rank"])) for r in rows])
s5 = np.array([score(int(r["rerank_K5_rank"])) for r in rows])
if sys.argv[1].endswith(".npz"):
    Z = np.load(sys.argv[1])
    margin = Z["own_val"][:, 0] - Z["own_val"][:, 1]
else:
    margin = np.array([int(v) for v in open(sys.argv[1]).read().replace("\n", "").split(",") if v.strip()]) * 1e-5
correct1 = np.array([int(r["retrieval_rank"]) == 1 for r in rows])
assert len(margin) == N
print(f"Z: {N} prompts; score without reranking {s0.mean():.3f}, K=3 {s3.mean():.3f}, K=5 {s5.mean():.3f}")

# 1. gain by margin decile (decile 1 = smallest margin)
order = np.argsort(margin, kind="stable")
print("\n1. gain of reranking the top 5 by margin decile (1 = smallest margin)")
print("decile | margin range      | retrieval top-1 correct | mean gain K=5 | harmed | gain per pair")
for d, idx in enumerate(np.array_split(order, 10), 1):
    g = s5[idx] - s0[idx]
    print(f"{d:6d} | {margin[idx].min():.4f}-{margin[idx].max():.4f} | {correct1[idx].mean():23.1%} | "
          f"{g.mean():+13.3f} | {(g < 0).mean():6.1%} | {g.mean() / 5:+.4f}")


def run(order_, rounds, budget):
    """rounds = ((depth, margin ceiling or None), ...); pairs are served round by round in the order of order_."""
    depth = np.zeros(N, dtype=int)
    left, low = budget, 0
    for d, ceiling in rounds:
        for q in order_:
            if left <= 0:
                break
            if ceiling is not None and margin[q] >= ceiling:
                continue
            take = min(d - low, left)
            depth[q] += take
            left -= take
        low = d
    out = np.where(depth >= 5, s5, np.where(depth >= 3, s3, s0))
    return out.mean(), int(depth.sum())


rng = np.random.default_rng(0)
rand_order = rng.permutation(N)
asc, desc = order, order[::-1]
gain = s5 - s0
oracle = np.argsort(-gain, kind="stable")
print("\n2. score by time budget f (share of the 5N pairs the time allows; test servers reach about 0.3-0.7)")
print("   a = s12: K=5, prompt-number order | b = K=5, smallest margin first | c = current model.py: rounds 3-5, "
      "smallest margin first | d = rounds 3-5, largest margin first (control) | oracle = K=5, biggest gain first")
print("     f |     a     b     c     d | oracle")
for f in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
    B = int(f * 5 * N)
    a = run(np.arange(N), ((5, None),), B)[0]
    b = run(asc, ((5, None),), B)[0]
    c = run(asc, ((3, None), (5, None)), B)[0]
    dd = run(desc, ((3, None), (5, None)), B)[0]
    o = run(oracle, ((5, None),), B)[0]
    print(f"{f:5.1f} | {a:.3f} {b:.3f} {c:.3f} {dd:.3f} | {o:.3f}")

print("\n3. skipping the most certain prompts (margin ceiling at a quantile), unlimited time: score and pairs used")
print("  skip top % of margin | ceiling   | pairs used | score K=5 | score vs no skip")
full = s5.mean()
for skip in (0, 10, 20, 30, 40, 50):
    ceil = np.quantile(margin, 1 - skip / 100) if skip else None
    sc, used = run(asc, ((5, ceil),), 5 * N)
    print(f"  {skip:19d} | {ceil if ceil is not None else float('nan'):.4f} | {used / (5 * N):10.1%} | {sc:.3f} | {sc - full:+.3f}")

print("\n4. no sorting across prompts (prompt-number order; each prompt decides from its own margin only, so no")
print("   prompt's handling depends on other prompts): K=5 unless the margin is at or above the ceiling")
print("  skip % | ceiling | score at f=0.4 | f=0.5 | f=0.6 | f=0.8")
for skip in (0, 10, 20, 30, 40):
    ceil = np.quantile(margin, 1 - skip / 100) if skip else None
    cells = " | ".join(f"{run(np.arange(N), ((5, ceil),), int(f * 5 * N))[0]:.3f}" for f in (0.4, 0.5, 0.6, 0.8))
    print(f"  {skip:5d} | {ceil if ceil is not None else float('nan'):.4f} | {cells}")
