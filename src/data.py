"""Data loading, creation-time filtering, qrels, and grouped dev/test splits.

R9 restricts candidates and labels to posts available before the query.
This is not a historical snapshot: the dump contains final text without edits.
R12 allows retrospective score/accepted labels only when constructing qrels.
Retrieval reads text only; the LEAKY_ diagnostic is the sole metadata exception.
"""
import html
import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cqadupstack"

OTHER_MIN_SCORE = 1  # D8: non-accepted answers with score >= 1 receive relevance 1.
SPLIT_SEED = 650     # R5
N_DEV = {"unix": 300}  # Other forums are test-only.

# R1: remove moderator duplicate banners to prevent label leakage.
BANNER_RE = re.compile(
    r"<blockquote>(?:(?!</blockquote>).)*?(possible duplicate|already has an answer).*?</blockquote>",
    re.I | re.S)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def clean(text):
    """Convert HTML to plain text, preserving code content."""
    return WS_RE.sub(" ", html.unescape(TAG_RE.sub(" ", text or ""))).strip()


def ts(s):
    """Parse Stack Exchange UTC timestamps as POSIX seconds, independent of local timezone."""
    return datetime.fromisoformat(s[:19]).replace(tzinfo=timezone.utc).timestamp()


@dataclass
class Task:
    forum: str
    Q: dict                      # Raw questions.
    A: dict                      # Raw answers.
    queries: dict                # Query text after R1 cleaning.
    qrels: dict                  # qid -> {aid: relevance}, filtered by R9.
    exclude: dict                # The query's own answers (R2).
    q_time: dict                 # Question creation times in seconds.
    a_time: dict                 # Answer creation times in seconds.
    split: dict = field(default_factory=dict)  # "dev"/"test" -> [qid]
    stats: dict = field(default_factory=dict)  # Construction counts for reporting.

    def cutoff(self, qids):
        """R9: use each query's creation time as its retrieval cutoff."""
        return {q: self.q_time[q] for q in qids}

    def avail_time(self, aid):
        """R9: availability is max(answer time, parent time), including merged posts.

        This keeps the candidate pool identical across all representations.
        """
        p = self.A[aid]["parentid"]
        return max(self.a_time[aid], self.q_time.get(p, float("-inf")))

    def times(self, ids, kind):
        """Return availability times aligned with answer or question IDs."""
        if kind == "answer":
            return np.array([self.avail_time(i) for i in ids], dtype=np.float64)
        return np.array([self.q_time[i] for i in ids], dtype=np.float64)

    def answer_text(self, aid, rep="A"):
        """Representations: A=answer, B=title+answer, C=title+answer+parent body.

        Parent body comes last to prioritize the answer under encoder truncation.
        R9 separately checks availability; R12 permits only title/body inputs.
        """
        a = self.A[aid]
        body = clean(a["body"])
        p = self.Q.get(a["parentid"])
        if rep == "A" or p is None:
            return body
        if rep == "B":
            return f"{clean(p['title'])} {body}"
        return f"{clean(p['title'])} {body} {clean(BANNER_RE.sub(' ', p['body']))}"

    def question_text(self, qid):
        q = self.Q[qid]
        return f"{clean(q['title'])} {clean(BANNER_RE.sub(' ', q['body']))}"

    def subset(self, split):
        ids = self.split[split] if split != "all" else list(self.queries)
        return {q: self.queries[q] for q in ids}


def _grouped_split(queries, Q, forum):
    """R5/R10: split duplicate components so dev/test cannot share targets or answers."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for q in queries:
        for t in Q[q]["dups"]:
            if t in Q:
                parent[find(q)] = find(t)
    groups = {}
    for q in queries:
        groups.setdefault(find(q), []).append(q)
    comps = sorted((sorted(g, key=int) for g in groups.values()), key=lambda g: int(g[0]))
    random.Random(SPLIT_SEED).shuffle(comps)
    n_dev, dev, test = N_DEV.get(forum, 0), [], []
    for g in comps:
        (dev if len(dev) < n_dev else test).extend(g)
    return {"dev": sorted(dev, key=int), "test": sorted(test, key=int)}, len(comps)


@lru_cache(maxsize=4)
def load_task(forum):
    Q = json.load(open(RAW / forum / f"{forum}_questions.json"))
    A = json.load(open(RAW / forum / f"{forum}_answers.json"))
    q_time = {k: ts(v["creationdate"]) for k, v in Q.items()}
    a_time = {k: ts(v["creationdate"]) for k, v in A.items()}
    queries, qrels, exclude = {}, {}, {}
    st = {"with_dup": 0, "rel_dropped_future": 0, "dropped_no_rel2_after_time_filter": 0}
    for qid, q in Q.items():
        tq = q_time[qid]
        rel, had_rel2 = {}, False
        for t in q["dups"]:
            if t not in Q:
                continue
            acc = Q[t].get("acceptedanswer")
            for aid in Q[t]["answers"]:
                if aid not in A:
                    continue
                grade = 2 if aid == acc else (1 if A[aid]["score"] >= OTHER_MIN_SCORE else 0)
                had_rel2 |= grade == 2
                if grade == 0:
                    continue
                # R9: use the same availability boundary as retrieval candidates.
                if max(a_time[aid], q_time[t]) >= tq:
                    st["rel_dropped_future"] += 1
                    continue
                rel[aid] = max(rel.get(aid, 0), grade)
        if had_rel2:
            st["with_dup"] += 1
        if 2 not in rel.values():
            st["dropped_no_rel2_after_time_filter"] += had_rel2
            continue  # Require at least one available grade-2 answer.
        # R2: retain explicit self-answer exclusions as an additional guard.
        exclude[qid] = {a for a in q["answers"] if a in A} - set(rel)
        queries[qid] = f"{clean(q['title'])} {clean(BANNER_RE.sub(' ', q['body']))}"
        qrels[qid] = rel
    split, n_groups = _grouped_split(queries, Q, forum)
    st.update({"queries": len(queries), "dup_groups": n_groups})
    return Task(forum, Q, A, queries, qrels, exclude, q_time, a_time, split, st)


def assert_temporal(run, task, kind="answer"):
    """Legacy entry point for the R9 guard in src/protocol.py."""
    from src.protocol import assert_temporal as _at
    return _at(run, task, kind)


def write_qrels(task, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for qid in sorted(task.qrels, key=int):
            for aid, r in sorted(task.qrels[qid].items()):
                f.write(f"{qid} 0 {aid} {r}\n")
