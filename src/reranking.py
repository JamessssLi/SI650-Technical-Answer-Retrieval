"""Controlled prefix reranking and observable transformer truncation."""
import time

import numpy as np

from src.retrieval import CrossEncoderReranker, require_finite


def query_inputs(task, qids, form):
    """Use only the original question; preserve full text without character clipping."""
    from src.data import clean
    if form == "full":
        return {q: task.queries[q] for q in qids}
    if form == "title":
        return {q: clean(task.Q[q]["title"]) for q in qids}
    raise ValueError("Only approved full and title inputs are available")


def reorder_prefix(documents, scores, depth):
    """Keep candidate membership and tail order; never mix incompatible score scales."""
    if not isinstance(depth, int) or not 0 < depth <= len(documents):
        raise ValueError("Invalid reranking depth")
    if len({d for d, _ in documents}) != len(documents):
        raise ValueError("Duplicate first-stage documents")
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (depth,):
        raise ValueError("Expected exactly one scalar logit per prefix document")
    require_finite(scores, "reranking logits")
    order = sorted(range(depth), key=lambda i: (-scores[i], i))
    ids = [documents[i][0] for i in order] + [d for d, _ in documents[depth:]]
    return [(d, float(len(ids) - i)) for i, d in enumerate(ids)]


class DiagnosticReranker:
    """Reuse the existing model loader with explicit, measured pair tokenization."""

    def __init__(self, model_path, max_length=512, batch_size=16):
        import torch
        self.encoder = CrossEncoderReranker(model_path, max_length=max_length, device="cuda").model
        self.model = self.encoder.model.eval().float()
        self.tokenizer = self.encoder.tokenizer
        if not self.tokenizer.is_fast or not str(self.model.device).startswith("cuda"):
            raise RuntimeError("Diagnostics require a fast tokenizer and CUDA")
        if self.model.config.num_labels != 1:
            raise ValueError("Expected a single-logit reranker")
        self.max_length, self.batch_size = max_length, batch_size
        self.torch = torch
        self.model_load_device = str(self.model.device)

    def score(self, query, documents):
        """Return logits, exact retained-token counts, and separate inference timing."""
        torch, tok = self.torch, self.tokenizer
        query_length = len(tok(query, add_special_tokens=False, truncation=False)["input_ids"])
        doc_lengths = [len(x) for x in tok(documents, add_special_tokens=False, truncation=False)["input_ids"]]
        scores, lengths = [], []
        inference_seconds = 0.0
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start:start + self.batch_size]
            encoded = tok([query] * len(batch), batch, padding=True, truncation="longest_first",
                          max_length=self.max_length, return_tensors="pt")
            for i in range(len(batch)):
                sequence = encoded.sequence_ids(i)
                q_kept, d_kept = sequence.count(0), sequence.count(1)
                lengths.append({"query_tokens": query_length, "document_tokens": doc_lengths[start + i],
                                "query_tokens_kept": q_kept, "document_tokens_kept": d_kept,
                                "query_truncated": q_kept < query_length,
                                "document_truncated": d_kept < doc_lengths[start + i]})
            torch.cuda.synchronize()
            started = time.perf_counter()
            features = {key: value.to("cuda") for key, value in encoded.items()}
            with torch.inference_mode():
                logits = self.model(**features, return_dict=True).logits
            if logits.shape != (len(batch), 1):
                raise ValueError("Unexpected model output shape")
            scores.extend(logits[:, 0].float().cpu().tolist())
            torch.cuda.synchronize()
            inference_seconds += time.perf_counter() - started
        require_finite(np.asarray(scores), "reranking logits")
        return scores, lengths, inference_seconds
