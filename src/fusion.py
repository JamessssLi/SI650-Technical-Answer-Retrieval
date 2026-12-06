"""Deterministic score fusion over validated, truncated retrieval lists."""
import math


def _validate(run):
    for docs in run.values():
        if not docs or len({d for d, _ in docs}) != len(docs):
            raise ValueError("Fusion requires nonempty lists with unique document IDs")
        if any(not math.isfinite(score) for _, score in docs):
            raise ValueError("Fusion input scores must be finite")
        if any(a[1] < b[1] for a, b in zip(docs, docs[1:])):
            raise ValueError("Fusion input scores must be descending")


def _normalize(docs):
    low, high = docs[-1][1], docs[0][1]
    if high == low:
        return {doc: 1.0 for doc, _ in docs}
    return {doc: (score - low) / (high - low) for doc, score in docs}


def weighted_fusion(left, right, alpha, k=100):
    """Mix per-query min-max scores; missing candidates contribute zero.

    Alpha weights the left source. Endpoints reproduce that source exactly.
    A flat retrieved list receives score one, with missing documents still zero.
    Score ties use best source rank, left rank, right rank, then document ID.
    """
    if not math.isfinite(alpha) or not 0 <= alpha <= 1 or type(k) is not int or k < 1:
        raise ValueError("Invalid fusion weight or cutoff")
    if not left or set(left) != set(right):
        raise ValueError("Fusion sources must cover the same nonempty query set")
    _validate(left)
    _validate(right)
    if alpha in (0, 1):
        source = left if alpha == 1 else right
        return {qid: list(docs[:k]) for qid, docs in source.items()}
    output = {}
    for qid in left:
        ls, rs = _normalize(left[qid]), _normalize(right[qid])
        lr = {d: i for i, (d, _) in enumerate(left[qid])}
        rr = {d: i for i, (d, _) in enumerate(right[qid])}
        absent = max(len(lr), len(rr)) + 1
        scores = {d: alpha * ls.get(d, 0.0) + (1 - alpha) * rs.get(d, 0.0) for d in ls.keys() | rs.keys()}
        ordered = sorted(scores, key=lambda d: (-scores[d], min(lr.get(d, absent), rr.get(d, absent)),
                                                lr.get(d, absent), rr.get(d, absent), str(d)))
        output[qid] = [(d, scores[d]) for d in ordered[:k]]
    return output


def select_weight(scores, left_score, right_score, tolerance=1e-6):
    """Prefer an endpoint in a metric tie, then proximity to the stronger source."""
    best = max(scores.values())
    eligible = [a for a, score in scores.items() if best - score <= tolerance]
    preferred = 1.0 if left_score >= right_score else 0.0
    return min(eligible, key=lambda a: (a not in (0, 1), abs(a - preferred), a))


def select_system(scores, complexity=None, tolerance=1e-6):
    """Prefer fewer constituent runs in a metric tie, then a stable identifier."""
    complexity = complexity or {}
    best = max(scores.values())
    return min((name for name in scores if best - scores[name] <= tolerance),
               key=lambda name: (complexity.get(name, 1), name))
