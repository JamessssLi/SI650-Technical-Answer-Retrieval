"""Linear-gain retrieval metrics, ranx cross-checks, and paired significance tests."""
import numpy as np
from scipy import stats

METRICS = ["nDCG@10", "Recall@100", "MRR@10", "Success@1"]
RANX_NAMES = {"nDCG@10": "ndcg@10", "Recall@100": "recall@100", "MRR@10": "mrr@10", "Success@1": "hit_rate@1"}


def _dcg(gains):
    return sum(g / np.log2(i + 2) for i, g in enumerate(gains))


def per_query(run, qrels):
    """Return metric arrays sorted by query ID, scoring missing queries as zero."""
    qids = sorted(qrels, key=int)
    res = {m: [] for m in METRICS}
    for qid in qids:
        rel = qrels[qid]
        ranked = [d for d, _ in run.get(qid, [])]
        ideal = _dcg(sorted(rel.values(), reverse=True)[:10])
        res["nDCG@10"].append(_dcg([rel.get(d, 0) for d in ranked[:10]]) / ideal)
        n_rel = sum(1 for v in rel.values() if v > 0)
        res["Recall@100"].append(sum(1 for d in ranked[:100] if rel.get(d, 0) > 0) / n_rel)
        first = next((i for i, d in enumerate(ranked[:10]) if rel.get(d, 0) > 0), None)
        res["MRR@10"].append(0.0 if first is None else 1.0 / (first + 1))
        res["Success@1"].append(float(bool(ranked) and rel.get(ranked[0], 0) > 0))
    return {m: np.asarray(v) for m, v in res.items()}


def summarize(run, qrels):
    return {m: float(v.mean()) for m, v in per_query(run, qrels).items()}


def ranx_check(run, qrels, tol=1e-4):
    """Recompute metrics with ranx and fail if any difference exceeds tolerance."""
    from ranx import Qrels, Run, evaluate
    rq = Qrels({q: {d: int(r) for d, r in rel.items()} for q, rel in qrels.items()})
    rr = Run({q: {d: float(s) for d, s in docs} for q, docs in run.items() if docs})
    theirs = evaluate(rq, rr, list(RANX_NAMES.values()))
    ours = summarize(run, qrels)
    diffs = {m: abs(ours[m] - theirs[RANX_NAMES[m]]) for m in METRICS}
    if max(diffs.values()) > tol:
        raise AssertionError(f"ranx mismatch: ours={ours} ranx={theirs}")
    return theirs


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values, returned in the original input order.

    Missing comparisons must be represented explicitly by the caller, not dropped.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("pvalues must be a finite one-dimensional array in [0, 1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def paired_values(a, b, n_boot=10000, seed=650):
    """Two-sided paired t-test and percentile bootstrap for b - a.

    Resample query pairs; intervals are pointwise, not multiplicity-adjusted.
    Constant zero differences give p=1; constant nonzero differences give p=0
    as the zero-variance limit, explicitly flagged in the output.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2:
        raise ValueError("Provide equally sized one-dimensional paired arrays with at least two observations")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Paired observations must be finite")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    d = b - a
    constant = bool(np.all(d == d[0]))
    pvalue = (1.0 if d[0] == 0 else 0.0) if constant else float(stats.ttest_rel(b, a).pvalue)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for start in range(0, n_boot, 1000):
        size = min(1000, n_boot - start)
        boots[start:start + size] = d[rng.integers(0, len(d), (size, len(d)))].mean(axis=1)
    return {"delta": float(d.mean()), "p_ttest": pvalue,
            "ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
            "n": len(d), "constant_difference": constant,
            "win": int((d > 1e-9).sum()), "tie": int((np.abs(d) <= 1e-9).sum()),
            "loss": int((d < -1e-9).sum())}


def paired_test(run_a, run_b, qrels, metric="nDCG@10", n_boot=10000, seed=650):
    """Compare runs on the same qrels; positive delta favors run_b."""
    return paired_values(per_query(run_a, qrels)[metric], per_query(run_b, qrels)[metric], n_boot, seed)
