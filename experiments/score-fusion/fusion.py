"""Fusing the FG-CLIP 2 similarity with the MiniCPM-V-4.7-1B score on validation set Z; CPU only, saved scores.

Inputs: the MiniCPM-V scores of the FG-CLIP 2 top 10 (run 20261121_232836, scores.npy, in the candidate order of
run 20261121_230749) and the FG-CLIP 2 similarities of the same candidates measured on Kaggle (margin_z.npz,
ref_sim). The correct image of prompt i is image i. Like submission16, the first K candidates are reordered and the
rest keep the retrieval order; score = mean (R@1 + NDCG@5) / 2. Fusion weights are chosen on the even prompts and
reported on the odd ones (and the reverse), so the gain is not tuned on the prompts it is measured on.

usage (repository root): python3 tmp/20261122_035000_score-fusion/fusion.py <margin_z.npz> [K=5]
"""
import math, sys
import numpy as np

Z = np.load(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
m = np.load("experiments/20261121_232836_rerank-minicpm-fgclip2/z4000/scores.npy").astype(np.float64)
fg = Z["ref_sim"].astype(np.float64); idx = Z["ref_idx"]
N = len(m); gold = (idx == np.arange(N)[:, None])  # column of the correct image, if any


def evaluate(key, rows):
    """key: (N, 10) array, higher first among the first K columns; the rest keep their order."""
    total = r1 = 0.0
    for q in rows:
        order = list(np.argsort(-key[q, :K], kind="stable")) + list(range(K, 10))
        hit = [j for j, c in enumerate(order[:5]) if gold[q, c]]
        if hit:
            r = hit[0] + 1
            total += ((1.0 if r == 1 else 0.0) + 1 / math.log2(r + 1)) / 2
            r1 += r == 1
    return total / len(rows), r1 / len(rows)


def zscore(a):
    s = a[:, :K]; mu, sd = s.mean(1, keepdims=True), s.std(1, keepdims=True) + 1e-9
    out = np.full_like(a, -1e9); out[:, :K] = (s - mu) / sd
    return out


rank = np.tile(np.arange(10, dtype=np.float64), (N, 1))
methods = {
    "raw: MiniCPM + w x FG cosine": (lambda w: m + w * fg, [0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]),
    "z-score within top K: z(MiniCPM) + w x z(FG)": (lambda w: zscore(m) + w * zscore(fg),
                                                    [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]),
    "rank prior: MiniCPM - w x retrieval rank": (lambda w: m - w * rank, [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]),
}
even, odd, every = np.arange(0, N, 2), np.arange(1, N, 2), np.arange(N)
base = evaluate(m, every)
print(f"Z, K={K}: MiniCPM alone {base[0]:.4f} (R@1 {base[1]:.4f}); FG-CLIP 2 alone {evaluate(fg, every)[0]:.4f}")
for name, (make, grid) in methods.items():
    print(f"\n{name}")
    print("   w     | all prompts score  R@1")
    for w in grid:
        s, r = evaluate(make(w), every)
        print(f"   {w:<7} | {s:.4f} ({s - base[0]:+.4f})  {r:.4f}")
    # honest estimate: choose w on one half, report on the other
    held = []
    for tune, test in ((even, odd), (odd, even)):
        w_best = max(grid, key=lambda w: evaluate(make(w), tune)[0])
        held.append((w_best, evaluate(make(w_best), test)[0] - evaluate(m, test)[0]))
    print(f"   chosen on one half, gain on the other: w {held[0][0]} -> {held[0][1]:+.4f}, w {held[1][0]} -> {held[1][1]:+.4f}")
