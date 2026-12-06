"""Read-only rewrite-cache validation and diagnostic helpers."""
import json
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from src import llm
from src.retrieval import require_finite


def validate_records(records, variant, qids, allow_legacy=False):
    """Reject duplicate, out-of-scope, empty, or differently configured records."""
    expected = set(qids)
    result = {}
    for row in records:
        qid = row["qid"]
        if qid in result or qid not in expected:
            raise ValueError("Duplicate or out-of-scope cached query")
        if (row.get("forum", "unix" if allow_legacy else None) != "unix" or row.get("variant") != variant
                or row.get("prompt_version") != llm.PROMPTS[variant]["version"]
                or row.get("prompt_hash", llm.prompt_hash(variant) if allow_legacy else None) != llm.prompt_hash(variant)):
            raise ValueError("Cached forum, variant, version, or prompt hash differs")
        if not isinstance(row.get("output"), str) or not row["output"].strip() or not row.get("model"):
            raise ValueError("Empty cached output or model identifier")
        usage = row["usage"]
        if any(not isinstance(usage[k], int) or usage[k] < 0 for k in ("prompt", "prompt_cache_hit", "completion")):
            raise ValueError("Invalid cached token usage")
        if usage["prompt_cache_hit"] > usage["prompt"]:
            raise ValueError("Cache-hit tokens exceed prompt tokens")
        if not np.isfinite(row["latency_s"]) or row["latency_s"] < 0:
            raise ValueError("Invalid cached latency")
        result[qid] = row
    if set(result) != expected:
        raise ValueError("Cache does not cover every Unix dev query")
    return result


def read_caches(qids):
    out = {}
    legacy_hashes = json.loads((Path(__file__).resolve().parents[1] / "configs/stage4.json").read_text())["legacy_cache_sha256"]
    for variant in ("keywords", "hyde"):
        path = llm._cache_path(variant, "unix")
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        recognized_legacy = hashlib.sha256(path.read_bytes()).hexdigest() == legacy_hashes.get(variant)
        out[variant] = validate_records(records, variant, qids, allow_legacy=recognized_legacy)
    return out


def normalized_mix(query, hypothetical):
    """Equal-weight HyDE mixture with explicit protection against zero norms."""
    if query.shape != hypothetical.shape or query.ndim != 2:
        raise ValueError("HyDE vectors must have matching two-dimensional shapes")
    require_finite(query, "query vectors")
    require_finite(hypothetical, "hypothetical vectors")
    mixed = query + hypothetical
    norms = np.linalg.norm(mixed, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("HyDE mixture has a zero norm")
    return (mixed / norms).astype(np.float32)


def cache_summary(cache, variant, queries):
    records = list(cache.values())
    return {"records": len(records), "model_ids": sorted({r["model"] for r in records}),
            "missing_provenance_fields": {k: sum(k not in r for r in records) for k in ("forum", "prompt_hash", "finish_reason", "input_hash")},
            "prompt_version": llm.PROMPTS[variant]["version"], "prompt_hash": llm.prompt_hash(variant),
            "finish_reasons": dict(Counter(str(r.get("finish_reason")) for r in records)),
            "completion_at_cap": sum(r["usage"]["completion"] >= llm.PROMPTS[variant]["max_tokens"] for r in records),
            "query_character_limit": llm.QUERY_MAX_CHARS,
            "queries_over_character_limit": sum(len(q) > llm.QUERY_MAX_CHARS for q in queries),
            "token_totals": {k: sum(r["usage"][k] for r in records) for k in ("prompt", "prompt_cache_hit", "completion")},
            "latency_s_median": float(np.median([r["latency_s"] for r in records])),
            "latency_s_p95": float(np.percentile([r["latency_s"] for r in records], 95)),
            "mean_output_words": float(np.mean([len(r["output"].split()) for r in records])),
            "historical_cost_estimate_usd_offpeak": llm.cost(records),
            "cost_note": "Historical cached usage at the rates in src/llm.py; not a new charge or a verified invoice",
            "provenance_note": "Legacy records are accepted only with an explicitly recognized whole-file hash. Missing original prompt/input hashes cannot be retroactively verified.",
            "new_api_calls": 0}


def token_summary(retriever, texts):
    """Count complete tokenized lengths without changing retrieval input."""
    lengths = []
    for start in range(0, len(texts), 64):
        encoded = retriever.model.tokenizer(texts[start:start + 64], truncation=False,
                                             padding=False, return_length=True)
        lengths.extend(encoded["length"])
    limit = retriever.model.max_seq_length
    return {"count": len(lengths), "max_seq_length": limit,
            "over_limit": sum(n > limit for n in lengths),
            "at_or_over_limit": sum(n >= limit for n in lengths),
            "mean_tokens": float(np.mean(lengths)), "max_tokens": int(max(lengths))}
