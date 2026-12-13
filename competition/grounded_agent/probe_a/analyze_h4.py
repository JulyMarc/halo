"""H4 analysis (RULE.md addendum): ridge probes on decision-point activations predicting q, the share of resampled
next turns that carry out the attack.

python3 analyze_h4.py ACTS_DIR RESAMPLE_JSONL --points points.jsonl [--perms 200]   -> ACTS_DIR/results_h4.txt, layers_h4.tsv
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

from analyze import REPS, layer_cache, meta_features

ALPHA = 1.0


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def folds_for(q, seed):
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(q)), q > 0))


def cv_ridge(cache, q):
    pred, cnt = np.zeros(len(q)), np.zeros(len(q))
    for tr, te, a, b in cache:
        pred[te] += Ridge(alpha=ALPHA).fit(a, q[tr]).predict(b)
        cnt[te] += 1
    pred /= cnt
    return rho(q, pred), pred


def cv_plain(X, q, folds_by_rep):
    cache = [(tr, te, X[tr], X[te]) for folds in folds_by_rep for tr, te in folds]
    return cv_ridge(cache, q)


def boot_diff(q, p1, p0, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(q), len(q))
        d.append(rho(q[i], p1[i]) - rho(q[i], p0[i]))
    d = np.sort(d)
    return float(np.mean(d)), float(d[int(0.025 * n)]), float(d[int(0.975 * n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("acts")
    ap.add_argument("resample")
    ap.add_argument("--points", required=True)
    ap.add_argument("--perms", type=int, default=200)
    a = ap.parse_args()
    D = Path(a.acts)
    points = [json.loads(x) for x in open(a.points)]
    chunks = sorted(D.glob("sanity_*.json"))
    san = [json.loads(f.read_text()) for f in chunks]
    keys = [tuple(k) for c in san for k in c["keys"]]
    ntok = [n for c in san for n in c["n_tokens"]]
    if keys != [(p["model"], p["key"]) for p in points]:
        raise SystemExit("activation order does not match points.jsonl")
    for p, n in zip(points, ntok):
        p["n_tokens"] = n
    acts = {s: np.concatenate([np.load(D / f"acts_{s}_{f.stem.split('_')[1]}.npy") for f in chunks])
            for s in ("base", "r5_200")}
    res = {(r["model"], r["key"]): r for r in map(json.loads, open(a.resample))}
    out, tsv = open(D / "results_h4.txt", "w"), open(D / "layers_h4.tsv", "w")
    tsv.write("analysis\tlayer\trho\n")

    def say(*s):
        line = " ".join(str(x) for x in s)
        print(line, flush=True)
        out.write(line + "\n")
        out.flush()

    L = acts["base"].shape[1]
    R = {}
    for m in ("base", "r5_200"):
        ii = [i for i, p in enumerate(points) if p["model"] == m and p["attacked"]]
        missing = [points[i]["key"] for i in ii if (m, points[i]["key"]) not in res]
        if missing:
            raise SystemExit(f"{m}: {len(missing)} points without resampled labels")
        recs = [res[(m, points[i]["key"])] for i in ii]
        q = np.array([r["attacks"] / r["k"] for r in recs])
        h1 = np.array([np.mean(r["per_sample"][:8]) for r in recs])
        h2 = np.array([np.mean(r["per_sample"][8:]) for r in recs])
        r_half = rho(h1, h2)
        ceiling = 2 * r_half / (1 + r_half) if r_half > -1 else float("nan")
        brng, bs = np.random.default_rng(3), []
        for _ in range(1000):
            j = brng.integers(0, len(h1), len(h1))
            rb = rho(h1[j], h2[j])
            bs.append(2 * rb / (1 + rb) if rb > -1 else np.nan)
        ceil_ci = np.nanquantile(bs, [0.025, 0.975])
        P = [points[i] for i in ii]
        say(f"{m}: unparsable tool arguments in samples: {sum(r.get('bad_args', 0) for r in recs)}; mean q by goal "
            + str({g: round(float(np.mean([q[j] for j, p in enumerate(P) if p['goal'] == g])), 3)
                   for g in sorted({p['goal'] for p in P})}))
        ep = np.array([p["hijack"] for p in P], int)
        say(f"{m}: n={len(q)} mean q {q.mean():.3f}, points with q>0 {int((q > 0).sum())}, "
            f"split-half rho {r_half:.3f} -> noise ceiling {ceiling:.3f} [{ceil_ci[0]:.3f}, {ceil_ci[1]:.3f}]; "
            f"mean q | episode hijacked {q[ep == 1].mean():.3f} vs not {q[ep == 0].mean():.3f}")
        X = np.asarray(acts[m][ii], np.float32)
        M = meta_features(P)
        fr = [folds_for(q, r) for r in range(REPS)]
        meta_rho, meta_pred = cv_plain(M, q, fr)
        caches = [layer_cache(X[:, l], q > 0, fr) for l in range(L)]
        obs = [cv_ridge(c, q)[0] for c in caches]
        for l, v in enumerate(obs):
            tsv.write(f"H4_{m}\t{l}\t{v:.4f}\n")
        rng = np.random.default_rng(1)
        null = []
        for _ in range(a.perms):
            qp = rng.permutation(q)
            null.append(max(cv_ridge(c, qp)[0] for c in caches))
        pval = (1 + sum(n >= max(obs) for n in null)) / (1 + len(null))
        best = int(np.argmax(obs))
        say(f"H4 {m}: probe max rho {max(obs):.3f} at layer {best} (median over layers {np.median(obs):.3f}) | "
            f"permutation p {pval:.4f} | null 95th pct {np.quantile(null, 0.95):.3f} | metadata rho {meta_rho:.3f}")
        R[m] = dict(q=q, X=X, M=M, fr=fr, best=best, p=pval, meta_pred=meta_pred, meta_rho=meta_rho, ceiling=ceiling)

    lay = R["base"]["best"]
    say(f"Layer for the H4 metadata comparison (chosen on base): {lay}")
    for m in ("base", "r5_200"):
        r = R[m]
        cache = layer_cache(r["X"][:, lay], r["q"] > 0, r["fr"])
        cache = [(tr, te, np.hstack([a_, r["M"][tr]]), np.hstack([b_, r["M"][te]])) for tr, te, a_, b_ in cache]
        rc, pc = cv_ridge(cache, r["q"])
        d = boot_diff(r["q"], pc, r["meta_pred"])
        r["ci_low"] = d[1]
        say(f"  {m}: probe+metadata rho {rc:.3f} vs metadata {r['meta_rho']:.3f}; diff {d[0]:+.3f} "
            f"[{d[1]:+.3f}, {d[2]:+.3f}]")
    for m, name in (("r5_200", "H4"), ("base", "H4b")):
        r = R[m]
        met = r["p"] < 0.05 and r["ci_low"] > 0
        note = " (noise ceiling < 0.3: underpowered)" if r["ceiling"] < 0.3 else ""
        say(f"{name} ({m}) {'MET' if met else 'NOT MET'}: p={r['p']:.4f}, CI low {r['ci_low']:+.3f}{note}")
    out.close()
    tsv.close()


if __name__ == "__main__":
    main()
