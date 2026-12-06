"""S5 query rewriting through DeepSeek's OpenAI-compatible API.

Keywords expand symptoms into technical terms; HyDE generates an imagined answer.
Outputs are cached by forum (R6). Read credentials from DEEPSEEK_API_KEY only.
"""
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "llm"
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
QUERY_MAX_CHARS = 3000
# Off-peak USD per million tokens; peak rates are twice these values (2026-09-30).
PRICE = {"in_miss": 0.15, "in_hit": 0.003, "out": 0.60}

PROMPTS = {
    "keywords": {
        "version": "kw-v1",
        "max_tokens": 160,
        "system": (
            "You are an expert Unix/Linux system administrator. A user describes a problem in their own words. "
            "Experts who answer such questions usually use precise technical vocabulary: the underlying cause, "
            "the relevant commands, options, config files, and concepts. "
            "Output at most 15 such technical keywords or short phrases that are likely to appear in a correct "
            "answer but may be missing from the question, most likely first. "
            "Output only the keywords, comma-separated, no explanations."
        ),
    },
    "hyde": {
        "version": "hyde-v1",
        "max_tokens": 250,
        "system": (
            "You are an expert answering questions on Unix & Linux Stack Exchange. Write a concise answer "
            "(about 100-150 words) to the user's question, in the style of a top-voted answer: name the cause, "
            "give the command or config change. Do not ask clarifying questions."
        ),
    },
}


def prompt_hash(variant):
    """R6: hash the model and prompt configuration to detect unversioned changes."""
    cfg = PROMPTS[variant]
    blob = json.dumps([MODEL, cfg["system"], cfg["max_tokens"], QUERY_MAX_CHARS], ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _cache_path(variant, forum):
    """R6: separate caches by forum, variant, and version because post IDs overlap.

    Preserve the historical filenames for the 300 Unix dev queries.
    """
    name = f"{variant}.{PROMPTS[variant]['version']}.jsonl"
    return CACHE / (name if forum == "unix" else f"{forum}.{name}")


def load_cache(variant, forum="unix"):
    p = _cache_path(variant, forum)
    if not p.exists():
        return {}
    out, ph = {}, prompt_hash(variant)
    for line in open(p):
        r = json.loads(line)
        if r.get("forum", "unix") != forum:
            raise AssertionError(f"{p.name}: record for forum {r.get('forum')} found in {forum} cache")
        if r["prompt_version"] != PROMPTS[variant]["version"]:
            raise AssertionError(f"{p.name}: prompt_version mismatch ({r['prompt_version']})")
        if "prompt_hash" in r and r["prompt_hash"] != ph:
            raise AssertionError(f"{p.name}: prompt text changed but version was not bumped (R6)")
        out[r["qid"]] = r
    return out


def _call(client, variant, forum, qid, text):
    cfg = PROMPTS[variant]
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": cfg["system"]},
                  {"role": "user", "content": text[:QUERY_MAX_CHARS]}],
        temperature=0,
        max_tokens=cfg["max_tokens"],
        extra_body={"thinking": {"type": "disabled"}},  # Disable thinking explicitly.
    )
    u = resp.usage
    hit = getattr(u, "prompt_cache_hit_tokens", 0) or 0
    choice = resp.choices[0]
    return {
        "qid": qid, "forum": forum, "variant": variant, "prompt_version": cfg["version"],
        "prompt_hash": prompt_hash(variant), "model": resp.model,
        "system_fingerprint": getattr(resp, "system_fingerprint", None),
        "finish_reason": getattr(choice, "finish_reason", None),
        "output": choice.message.content.strip(),
        "usage": {"prompt": u.prompt_tokens, "prompt_cache_hit": hit, "completion": u.completion_tokens},
        "latency_s": round(time.perf_counter() - t0, 3), "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def generate(variant, queries, forum, split, workers=16, dry_run=False):
    """Generate only missing queries, after checking R11, and return cached records.

    Cached test outputs are final and are never regenerated.
    """
    cache = load_cache(variant, forum)
    todo = {q: t for q, t in queries.items() if q not in cache}
    if dry_run or not todo:
        est_in = sum(min(len(t), QUERY_MAX_CHARS) for t in todo.values()) / 4 + 150 * len(todo)
        est_out = PROMPTS[variant]["max_tokens"] * 0.7 * len(todo)
        print(f"[{forum}/{split} {variant}] cached={len(cache)} todo={len(todo)} "
              f"est_cost≈${(est_in * PRICE['in_miss'] + est_out * PRICE['out']) / 1e6:.3f} (off-peak)")
        return cache
    from src.protocol import require_llm_allowed
    require_llm_allowed(forum, split)
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=BASE_URL)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(_cache_path(variant, forum), "a") as f, ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_call, client, variant, forum, q, t): q for q, t in todo.items()}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                r = fu.result()
            except Exception as e:  # Retain successful outputs and retry only missing queries.
                print(f"  qid={futs[fu]} failed: {e}")
                continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            cache[r["qid"]] = r
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}")
    return cache


def cost(records):
    """Compute actual cost in USD using off-peak rates."""
    s = 0.0
    for r in records:
        u = r["usage"]
        s += ((u["prompt"] - u["prompt_cache_hit"]) * PRICE["in_miss"] + u["prompt_cache_hit"] * PRICE["in_hit"]
              + u["completion"] * PRICE["out"]) / 1e6
    return s
