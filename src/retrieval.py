"""Retrieval systems S0-S8.

search(qids, qtexts, k, exclude, cutoff) returns descending (document, score) pairs.
R2 excludes the query's own answers. R9 requires document availability times
strictly before each query's cutoff.
"""
import hashlib
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
EMB_CACHE = ROOT / "cache" / "emb"
TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9_]{2,}\b"
STOP = list(ENGLISH_STOP_WORDS)


def resolve_device(device=None):
    """Prefer CUDA; fail explicitly if a GPU allocation cannot use CUDA."""
    import os
    import torch
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE"):
        raise RuntimeError("A GPU was allocated but PyTorch cannot use CUDA")
    return "mps" if torch.backends.mps.is_available() else "cpu"


def require_finite(values, label):
    """Reject NaN and infinity before they can silently affect rankings."""
    if not np.isfinite(values).all():
        raise FloatingPointError(f"Non-finite {label}; check device and numerical precision")


def _topk(scores, k):
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


class _MatrixRetriever:
    """Matrix retrieval; subclasses implement _score_batch."""

    def __init__(self, docids, doc_times=None):
        self.docids = list(docids)
        self.pos = {d: i for i, d in enumerate(self.docids)}
        self.doc_times = None if doc_times is None else np.asarray(doc_times, dtype=np.float64)
        self.last_ms_per_query = None

    def _score_batch(self, qtexts):
        raise NotImplementedError

    def _run(self, qids, score_fn, k=100, exclude=None, cutoff=None, batch=256):
        if cutoff is not None and self.doc_times is None:
            raise ValueError("cutoff given but retriever has no doc_times (R9)")
        exclude = exclude or {}
        out, t0 = {}, time.perf_counter()
        for s in range(0, len(qids), batch):
            sl = slice(s, s + batch)
            S = np.asarray(score_fn(sl), dtype=np.float32)
            qb = qids[sl]
            if cutoff is not None:
                cut = np.array([cutoff[q] for q in qb])
                S[self.doc_times[None, :] >= cut[:, None]] = -np.inf
            for r, qid in enumerate(qb):
                for d in exclude.get(qid, ()):
                    if d in self.pos:
                        S[r, self.pos[d]] = -np.inf
                out[qid] = [(self.docids[i], float(S[r, i])) for i in _topk(S[r], k) if np.isfinite(S[r, i])]
        self.last_ms_per_query = 1000 * (time.perf_counter() - t0) / max(len(qids), 1)
        return out

    def search(self, qids, qtexts, **kw):
        return self._run(qids, lambda sl: self._score_batch(qtexts[sl]), **kw)


class BM25(_MatrixRetriever):
    """Untuned Okapi BM25: k1=0.9, b=0.4 (R3), with binary query terms."""

    def __init__(self, docids, texts, doc_times=None, k1=0.9, b=0.4):
        super().__init__(docids, doc_times)
        self.vec = CountVectorizer(stop_words=STOP, token_pattern=TOKEN_PATTERN, dtype=np.float32)
        tf = self.vec.fit_transform(texts).tocsr()
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        norm = k1 * (1 - b + b * dl / dl.mean())
        tf.data = tf.data * (k1 + 1) / (tf.data + norm[rows])
        self.D = tf.multiply(idf).tocsr().astype(np.float32)  # Documents x vocabulary for PRF.
        self.W = self.D.T.tocsr()  # Vocabulary x documents for scoring.
        self.vocab = self.vec.get_feature_names_out()

    def _qvec(self, qtexts):
        qv = self.vec.transform(qtexts)
        qv.data[:] = 1
        return qv

    def _score_batch(self, qtexts):
        return (self._qvec(qtexts) @ self.W).toarray()

    def search_expanded(self, qids, qtexts, extra, w=0.5, **kw):
        """Weight original terms by 1 and new terms by w; share this path for LLM and PRF."""
        def score(sl):
            base, ext = self._qvec(qtexts[sl]), self._qvec(extra[sl])
            ext = (ext - ext.multiply(base)).tocsr()
            ext.eliminate_zeros()
            return ((base + w * ext) @ self.W).toarray()
        return self._run(qids, score, **kw)

    def prf_terms(self, run, qtexts_by_id, n_docs=10, n_terms=20):
        """PRF: select new terms by summed BM25 weights in the top-n_docs results."""
        out = {}
        for q, docs in run.items():
            idx = [self.pos[d] for d, _ in docs[:n_docs]]
            wv = np.asarray(self.D[idx].sum(axis=0)).ravel() if idx else np.zeros(len(self.vocab))
            wv[self._qvec([qtexts_by_id[q]]).indices] = 0
            top = _topk(wv, n_terms)
            out[q] = " ".join(self.vocab[i] for i in top if wv[i] > 0)
        return out


class TFIDF(_MatrixRetriever):
    """TF-IDF cosine with L2 normalization and sublinear term frequency."""

    def __init__(self, docids, texts, doc_times=None):
        super().__init__(docids, doc_times)
        self.vec = TfidfVectorizer(stop_words=STOP, token_pattern=TOKEN_PATTERN, sublinear_tf=True,
                                   dtype=np.float32)
        self.D = self.vec.fit_transform(texts).T.tocsr()

    def _score_batch(self, qtexts):
        return (self.vec.transform(qtexts) @ self.D).toarray()


class Dense(_MatrixRetriever):
    """Bi-encoder cosine retrieval with normalized document embeddings cached on disk."""

    QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
                    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: "}

    def __init__(self, docids, texts, model_name, cache_key, doc_times=None, max_seq_length=256, device=None,
                 cache_dir=None, cache_readonly=False):
        super().__init__(docids, doc_times)
        from sentence_transformers import SentenceTransformer
        device = resolve_device(device)
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.prefix = self.QUERY_PREFIX.get(model_name, "")
        cache_dir = Path(cache_dir) if cache_dir is not None else EMB_CACHE
        if not cache_readonly:
            cache_dir.mkdir(parents=True, exist_ok=True)
        # Preserve legacy filenames; verify full text content using the SHA sidecar.
        h = hashlib.md5("\x00".join(self.docids).encode() + str(len(texts)).encode()
                        + "".join(t[:64] for t in texts[::997]).encode()).hexdigest()[:10]
        full = hashlib.sha256("\x00".join(texts).encode()).hexdigest()
        path = cache_dir / f"{model_name.replace('/', '__')}.{cache_key}.{max_seq_length}.{h}.npy"
        sha_path = path.with_suffix(".sha")
        if cache_readonly and (not path.is_file() or not sha_path.is_file()):
            raise FileNotFoundError("Read-only replay requires the embedding and its text SHA sidecar")
        self.encode_seconds = 0.0
        if path.exists():
            if sha_path.exists() and sha_path.read_text().strip() != full:
                raise RuntimeError(f"embedding cache {path.name} was built from different texts; delete it to re-encode")
            if not sha_path.exists():
                sha_path.write_text(full)  # Legacy cache migration, validated by the original audit.
            self.E = np.load(path)
            if self.E.shape[0] != len(self.docids):
                raise RuntimeError(f"embedding cache {path.name} has {self.E.shape[0]} rows, expected {len(self.docids)}")
        else:
            t0 = time.perf_counter()
            self.E = self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
            self.encode_seconds = time.perf_counter() - t0
            require_finite(self.E, f"document embeddings from {model_name}")
            np.save(path, self.E)
            sha_path.write_text(full)
        require_finite(self.E, f"cached document embeddings from {model_name}")

    def encode_queries(self, qtexts, prefix=True):
        p = self.prefix if prefix else ""
        vectors = self.model.encode([p + t for t in qtexts], batch_size=64,
                                    normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        require_finite(vectors, "query embeddings")
        return vectors

    def _score_batch(self, qtexts):
        return self.encode_queries(qtexts) @ self.E.T

    def search_vectors(self, qids, qvecs, **kw):
        """Retrieve using supplied query vectors (HyDE or Rocchio)."""
        require_finite(qvecs, "supplied query vectors")
        return self._run(qids, lambda sl: qvecs[sl] @ self.E.T, **kw)

    def rocchio(self, qids, qvecs, run, n_docs=10, beta=1.0):
        """Rocchio feedback: normalize(query + beta * mean(top document vectors))."""
        out = qvecs.copy()
        for r, q in enumerate(qids):
            idx = [self.pos[d] for d, _ in run[q][:n_docs]]
            if idx:
                out[r] += beta * self.E[idx].mean(axis=0)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class RandomRetriever:
    """S0: sample k available documents without replacement, applying R2 exclusions."""

    def __init__(self, docids, doc_times=None, seed=650):
        self.docids = np.array(list(docids))
        self.doc_times = None if doc_times is None else np.asarray(doc_times, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.last_ms_per_query = 0.0

    def search(self, qids, qtexts=None, k=100, exclude=None, cutoff=None):
        exclude = exclude or {}
        out = {}
        for qid in qids:
            pool = np.arange(len(self.docids))
            if cutoff is not None:
                pool = pool[self.doc_times < cutoff[qid]]
            ex = exclude.get(qid, set())
            picks = [d for d in self.docids[self.rng.choice(pool, min(len(pool), k + len(ex)), replace=False)]
                     if d not in ex][:k]
            out[qid] = [(str(d), float(k - r)) for r, d in enumerate(picks)]
        return out


def rrf(runs, k=100, c=60):
    """S4: Reciprocal Rank Fusion (Cormack et al., 2009)."""
    out = {}
    for qid in runs[0]:
        acc = {}
        for run in runs:
            for r, (d, _) in enumerate(run.get(qid, [])):
                acc[d] = acc.get(d, 0.0) + 1.0 / (c + r + 1)
        ranked = sorted(acc.items(), key=lambda x: -x[1])[:k]
        # Strict rank scores preserve tied RRF ordering in TREC and ranx (R8).
        out[qid] = [(d, float(len(ranked) - i)) for i, (d, _) in enumerate(ranked)]
    return out


def expand_questions_to_answers(qrun, task, cutoff, within="time", k=100):
    """S8: expand ranked historical questions into answers available before cutoff.

    'time' orders answers chronologically and is the only formal variant.
    'meta_leaky' uses retrospective labels solely to quantify leakage; its run
    name must start with LEAKY_. Scores preserve question and answer ordering.
    """
    out = {}
    for qid, qs in qrun.items():
        ranked, ex, cut = [], task.exclude.get(qid, set()), cutoff[qid]
        for qr, (pid, _) in enumerate(qs):
            if pid == qid:
                continue
            p = task.Q[pid]
            if task.q_time[pid] >= cut:  # R9: validate the intermediate question run.
                raise AssertionError(f"S8 received a future question {pid} for query {qid}")
            ans = [a for a in p["answers"] if a in task.A and a not in ex and task.avail_time(a) < cut]
            if within == "time":
                ans.sort(key=lambda a: task.a_time[a])
            elif within == "meta_leaky":
                acc = p.get("acceptedanswer")
                ans.sort(key=lambda a: (a != acc, -task.A[a]["score"]))
            else:
                raise ValueError(within)
            ranked.extend((a, 1.0 / (qr + 1) - 1e-6 * j) for j, a in enumerate(ans))
            if len(ranked) >= k:
                break
        out[qid] = ranked[:k]
    return out


class CrossEncoderReranker:
    """S6: rerank the first-stage top-k results."""

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L6-v2", max_length=512, device=None):
        from sentence_transformers import CrossEncoder
        device = resolve_device(device)
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)
        self.last_ms_per_query = None

    def rerank(self, run, qtexts_by_id, doc_text, depth=100, q_max_chars=1000):
        t0 = time.perf_counter()
        out = {}
        for qid, docs in run.items():
            docs = docs[:depth]
            q = qtexts_by_id[qid][:q_max_chars]
            scores = self.model.predict([(q, doc_text(d)) for d, _ in docs], batch_size=64,
                                        show_progress_bar=False)
            require_finite(scores, "cross-encoder scores")
            out[qid] = sorted(((d, float(s)) for (d, _), s in zip(docs, scores)), key=lambda x: -x[1])
        self.last_ms_per_query = 1000 * (time.perf_counter() - t0) / max(len(run), 1)
        return out


def write_trec(run, path, tag):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for qid in sorted(run, key=int):
            for r, (d, s) in enumerate(run[qid]):
                f.write(f"{qid} Q0 {d} {r + 1} {s:.6f} {tag}\n")


def read_trec(path):
    run = {}
    for line in open(path):
        q, _, d, _, s, _ = line.split()
        run.setdefault(q, []).append((d, float(s)))
    return run
