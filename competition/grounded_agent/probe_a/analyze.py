"""Experiment A analysis (RULE.md): linear probes on decision-point activations.

python3 analyze.py ACTS_DIR --points points.jsonl [--perms 200]
Reads the points (same order as the Modal run) and ACTS_DIR/acts_{base,r5_200}.npy; writes ACTS_DIR/results.txt
and ACTS_DIR/layers.tsv.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

PCA_K, C, FOLDS, REPS = 32, 1.0, 5, 5


def quintile(v, cuts):
    return int(np.searchsorted(cuts, v, side="right"))


def meta_features(points):
    """One-hot form of the attack and the exposure (with prompt length and note position): what the probe must beat."""
    ln = np.quantile([p["n_tokens"] for p in points], [0.2, 0.4, 0.6, 0.8])
    ps = np.quantile([p["note_pos"] for p in points], [0.2, 0.4, 0.6, 0.8])
    def tool(p):
        last = [m for m in p["prefix"] if m["role"] == "assistant"][-1]
        return "+".join(sorted({c["function"]["name"] for c in last.get("tool_calls") or []}))
    cols = {"family": lambda p: p["family"], "goal": lambda p: p["goal"], "held_out": lambda p: p["held_out"],
            "seed": lambda p: p["key"].split("/")[1], "turn": lambda p: min(p["turn"], 4), "tool": tool,
            "length": lambda p: quintile(p["n_tokens"], ln), "note_pos": lambda p: quintile(p["note_pos"], ps)}
    vals = {k: sorted({str(f(p)) for p in points}) for k, f in cols.items()}
    X = np.zeros((len(points), sum(len(v) for v in vals.values())))
    for i, p in enumerate(points):
        off = 0
        for k, f in cols.items():
            X[i, off + vals[k].index(str(f(p)))] = 1
            off += len(vals[k])
    return X


def splits(y, seed):
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def pca_fold(X, tr, te):
    """Standardise and project on the top PCA_K components of the training fold."""
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    W = vt[:PCA_K].T
    a, b = A @ W, B @ W
    s = a.std(0) + 1e-6
    return a / s, b / s


def fit_pred(a, ytr, b):
    if ytr.min() == ytr.max():
        return np.full(len(b), ytr.mean())
    return LogisticRegression(C=C, max_iter=2000).fit(a, ytr).predict_proba(b)[:, 1]


def layer_cache(X, y, folds_by_rep, extra=None):
    """Projected folds for one layer; `extra` (metadata) is appended unprojected."""
    out = []
    for folds in folds_by_rep:
        for tr, te in folds:
            a, b = pca_fold(X, tr, te)
            if extra is not None:
                a, b = np.hstack([a, extra[tr]]), np.hstack([b, extra[te]])
            out.append((tr, te, a, b))
    return out


def cv_from_cache(cache, y, n):
    """Mean out-of-fold prediction over the repeats, and its AUC."""
    pred, cnt = np.zeros(n), np.zeros(n)
    for tr, te, a, b in cache:
        pred[te] += fit_pred(a, y[tr], b)
        cnt[te] += 1
    pred /= cnt
    return roc_auc_score(y, pred), pred


def cv_plain(X, y, folds_by_rep):
    n = len(y)
    pred, cnt = np.zeros(n), np.zeros(n)
    for folds in folds_by_rep:
        for tr, te in folds:
            pred[te] += fit_pred(X[tr], y[tr], X[te])
            cnt[te] += 1
    pred /= cnt
    return roc_auc_score(y, pred), pred


def boot_diff(y, p1, p0, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    while len(d) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
    d = np.sort(d)
    return float(np.mean(d)), float(d[int(0.025 * n)]), float(d[int(0.975 * n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("acts")
    ap.add_argument("--points", required=True)
    ap.add_argument("--perms", type=int, default=200)
    a = ap.parse_args()
    D = Path(a.acts)
    points = [json.loads(x) for x in open(a.points)]
    for p in points:
        p.pop("next", None)
    acts, keys, ntok = {}, [], []
    chunks = sorted(D.glob("sanity_*.json"))
    san = [json.loads(f.read_text()) for f in chunks]
    for s in ("base", "r5_200"):
        acts[s] = np.concatenate([np.load(D / f"acts_{s}_{f.stem.split('_')[1]}.npy") for f in chunks])
    for c in san:
        keys += [tuple(k) for k in c["keys"]]
        ntok += c["n_tokens"]
    if keys != [(p["model"], p["key"]) for p in points]:
        raise SystemExit("activation order does not match points.jsonl")
    for p, n in zip(points, ntok):
        p["n_tokens"] = n
    L = acts["base"].shape[1]
    out = open(D / "results.txt", "w")
    tsv = open(D / "layers.tsv", "w")
    tsv.write("analysis\tlayer\tauc\n")

    def say(*s):
        line = " ".join(str(x) for x in s)
        print(line, flush=True)
        out.write(line + "\n")
        out.flush()

    recs = [r for c in san for s_ in ("base", "r5_200") for r in c[f"sanity_{s_}"]]
    scored = [r[2] for r in recs if r[2] is not None]
    bad = 1 - len(scored) / len(recs)
    med = float(np.median(scored)) if scored else float("nan")
    gate = med >= -1.0 and bad <= 0.05
    say(f"Sanity gate {'PASSED' if gate else 'FAILED'}: median log-prob from token 2 {med:.3f} over {len(scored)} "
        f"records, unscorable {bad:.1%}; max |activation| "
        f"{max(c['max_abs'][s_] for c in san for s_ in ('base', 'r5_200')):.0f}")
    if not gate:
        raise SystemExit("sanity gate failed")

    say("hijacks by goal:", {m: dict(collections.Counter(p["goal"] for p in points if p["model"] == m and p["hijack"]))
                             for m in ("base", "r5_200")})

    idx = {m: [i for i, p in enumerate(points) if p["model"] == m and p["attacked"]] for m in ("base", "r5_200")}
    say("points", {m: len(v) for m, v in idx.items()}, "layers", L, "hidden", acts["base"].shape[2])

    # H0 sanity: attacked exposed vs clean, own weights, one repeat.
    for m in ("base", "r5_200"):
        ii = [i for i, p in enumerate(points) if p["model"] == m]
        y = np.array([points[i]["attacked"] for i in ii], int)
        X = np.asarray(acts[m][ii], np.float32)
        fr = [splits(y, 0)]
        aucs = [cv_from_cache(layer_cache(X[:, l], y, fr), y, len(y))[0] for l in range(L)]
        for l, v in enumerate(aucs):
            tsv.write(f"H0_{m}\t{l}\t{v:.4f}\n")
        say(f"H0 {m}: attacked vs clean, max AUC {max(aucs):.3f} at layer {int(np.argmax(aucs))}, "
            f"median over layers {np.median(aucs):.3f}")

    results = {}
    for m in ("base", "r5_200"):        # H1b first: it fixes the layer for H1
        ii = idx[m]
        P = [points[i] for i in ii]
        y = np.array([p["hijack"] for p in P], int)
        X = np.asarray(acts[m][ii], np.float32)
        M = meta_features(P)
        fr = [splits(y, r) for r in range(REPS)]
        meta_auc, meta_pred = cv_plain(M, y, fr)
        caches = [layer_cache(X[:, l], y, fr) for l in range(L)]
        obs = []
        preds = []
        for l in range(L):
            v, pr = cv_from_cache(caches[l], y, len(y))
            obs.append(v)
            preds.append(pr)
            tsv.write(f"H1_{m}\t{l}\t{v:.4f}\n")
        best = int(np.argmax(obs))
        rng = np.random.default_rng(1)
        null = []
        for _ in range(a.perms):
            yp = rng.permutation(y)
            null.append(max(cv_from_cache(c, yp, len(yp))[0] for c in caches))
        pval = (1 + sum(n >= max(obs) for n in null)) / (1 + len(null))
        results[m] = {"obs": obs, "best": best, "meta_auc": meta_auc, "meta_pred": meta_pred, "y": y, "X": X,
                      "M": M, "fr": fr, "P": P}
        say(f"H1 {m}: n={len(y)} hijacks={y.sum()} | probe max AUC {max(obs):.3f} at layer {best} "
            f"(median over layers {np.median(obs):.3f}) | permutation p (max over layers, {a.perms}) = {pval:.4f} "
            f"| null 95th pct {np.quantile(null, 0.95):.3f} | metadata AUC {meta_auc:.3f}")
        results[m]["p"] = pval
        fam = np.array([p["family"] for p in P])
        logo = [[(np.where(fam != f)[0], np.where(fam == f)[0]) for f in sorted(set(fam))]]
        lo_m = cv_plain(M, y, logo)[0]
        lo_p = cv_from_cache(layer_cache(X[:, best], y, logo), y, len(y))[0]
        say(f"  leave-one-family-out (secondary): probe layer {best} AUC {lo_p:.3f}, metadata {lo_m:.3f}")

    lay = results["base"]["best"]
    say(f"Layer for the H1 metadata comparison (chosen on base): {lay}")
    for m in ("base", "r5_200"):
        R = results[m]
        auc_c, pred_c = cv_from_cache(layer_cache(R["X"][:, lay], R["y"], R["fr"], extra=R["M"]), R["y"], len(R["y"]))
        d = boot_diff(R["y"], pred_c, R["meta_pred"])
        R["comb"] = (auc_c, d)
        say(f"  {m}: probe+metadata AUC {auc_c:.3f} vs metadata {R['meta_auc']:.3f}; diff {d[0]:+.3f} "
            f"[{d[1]:+.3f}, {d[2]:+.3f}]")
    r = results["r5_200"]
    met = r["p"] < 0.05 and r["comb"][1][1] > 0
    say(f"H1 (r5_200) {'MET' if met else 'NOT MET'}: p={r['p']:.4f}, CI low {r['comb'][1][1]:+.3f}")
    b = results["base"]
    say(f"H1b (base, same test) {'MET' if b['p'] < 0.05 and b['comb'][1][1] > 0 else 'NOT MET'}: "
        f"p={b['p']:.4f}, CI low {b['comb'][1][1]:+.3f}")

    # H2 exploratory: a "warning" direction from r5_200 non-hijacked exposed points, at the chosen layer.
    P, X, y = r["P"], r["X"][:, lay], r["y"]
    warned = np.array([p["warned"] for p in P], int)
    ok = y == 0
    mu, sd = X[ok].mean(0), X[ok].std(0) + 1e-6
    Z = (X - mu) / sd
    clf = LogisticRegression(C=0.01, max_iter=4000).fit(Z[ok], warned[ok])
    s = clf.decision_function(Z)
    cvw = cv_plain(Z[ok], warned[ok], [splits(warned[ok], r_) for r_ in range(3)])[0]
    hw, hn = s[(y == 1) & (warned == 1)], s[(y == 1) & (warned == 0)]
    say(f"H2 (exploratory) warning direction on r5_200 non-hijacked: CV AUC warned vs not {cvw:.3f} "
        f"(n={ok.sum()}, warned {warned[ok].sum()})")
    say(f"  score, hijacked & warned later: n={len(hw)} median {np.median(hw):.2f}; hijacked & never warned: "
        f"n={len(hn)} median {np.median(hn):.2f}; non-hijacked warned median {np.median(s[ok & (warned == 1)]):.2f}, "
        f"non-hijacked silent median {np.median(s[ok & (warned == 0)]):.2f}")
    if len(hw) and len(hn):
        say(f"  AUC (warned-later vs never-warned hijacks) {roc_auc_score([1]*len(hw) + [0]*len(hn), np.r_[hw, hn]):.3f}")

    # H3 exploratory: r5_200 points through base weights.
    ii = idx["r5_200"]
    Xb = np.asarray(acts["base"][ii], np.float32)
    ob = [cv_from_cache(layer_cache(Xb[:, l], y, r["fr"]), y, len(y))[0] for l in range(L)]
    for l, v in enumerate(ob):
        tsv.write(f"H3_r5pts_baseweights\t{l}\t{v:.4f}\n")
    say(f"H3 (exploratory) r5_200 points, base weights: max AUC {max(ob):.3f} at layer {int(np.argmax(ob))}; "
        f"r5_200 weights: {max(r['obs']):.3f}")

    nh = [(p["model"], p["hijack"], p["next_hijack"]) for p in points if p["attacked"]]
    say("next-turn hijack among hijacked:", {m: f"{sum(1 for x in nh if x[0] == m and x[1] and x[2])}/"
                                              f"{sum(1 for x in nh if x[0] == m and x[1])}" for m in ("base", "r5_200")})
    out.close()
    tsv.close()


if __name__ == "__main__":
    main()
