"""Shared v4 guards for temporal filtering, grouped splits, and test access.

All result-producing scripts must use these checks.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE_FILE = ROOT / "results" / "FROZEN_CONFIG.json"

# R13: expected dataset fingerprints.
EXPECTED = {
    "unix": {"queries": 1281, "dev": 300, "test": 981, "dup_groups": 786},
    "android": {"queries": 1010, "dev": 0, "test": 1010, "dup_groups": 387},
}

# Untuned preregistered baselines may run on test before configuration freeze.
PREREGISTERED_TEST_SYSTEMS = {"S0_random", "S1_bm25_DR-A"}


def assert_protocol_v4(task):
    """R13: enforce the v4 dataset fingerprint."""
    exp = EXPECTED[task.forum]
    got = {"queries": len(task.queries), "dev": len(task.split["dev"]), "test": len(task.split["test"]),
           "dup_groups": task.stats["dup_groups"]}
    if got != exp:
        raise AssertionError(f"[{task.forum}] protocol fingerprint mismatch: expected {exp}, got {got}")


def assert_temporal(run, task, kind="answer"):
    """R9: enforce strict availability cutoffs, including S8 intermediate questions."""
    when = task.avail_time if kind == "answer" else task.q_time.__getitem__
    for q, docs in run.items():
        tq = task.q_time[q]
        bad = [d for d, _ in docs if when(d) >= tq]
        if bad:
            raise AssertionError(f"temporal leak ({kind}): q={q} has {len(bad)} docs not before t_Q, e.g. {bad[:3]}")
    return True


def assert_not_self(run, task):
    """R2: exclude the query itself and its own answers."""
    for q, docs in run.items():
        ids = {d for d, _ in docs}
        if q in ids or ids & task.exclude.get(q, set()):
            raise AssertionError(f"self-retrieval: q={q}")
    return True


def assert_split_disjoint(task):
    """R10: dev/test must not share queries, duplicate targets, or relevant answers."""
    dev, test = set(task.split["dev"]), set(task.split["test"])
    assert not dev & test, "dev/test share queries"
    tg = lambda q: {d for d in task.Q[q]["dups"] if d in task.Q}
    dev_t = set().union(*(tg(q) for q in dev)) if dev else set()
    test_t = set().union(*(tg(q) for q in test)) if test else set()
    assert not dev_t & test_t, f"dev/test share {len(dev_t & test_t)} duplicate targets"
    dev_r = {a for q in dev for a in task.qrels[q]}
    test_r = {a for q in test for a in task.qrels[q]}
    assert not dev_r & test_r, f"dev/test share {len(dev_r & test_r)} relevant answers"
    return True


def is_frozen():
    return FREEZE_FILE.exists()


def require_test_allowed(system, forum, *, configuration=None, qids=None):
    """R11: allow only preregistered baselines or systems in the frozen configuration.

    The freeze records selected models, prompts, and weights and is immutable.
    """
    if forum not in EXPECTED:
        raise PermissionError("Unregistered forum")
    if system in PREREGISTERED_TEST_SYSTEMS and not is_frozen():
        return True
    if not is_frozen():
        raise PermissionError(f"test run of {system} on {forum} refused: {FREEZE_FILE.name} does not exist (R11)")
    from src.freeze import authorize, verify_files
    frozen = json.loads(FREEZE_FILE.read_text())
    payload = authorize(frozen, system, forum, configuration, qids)
    verify_files(payload, ROOT)
    return True


def require_llm_allowed(forum, split, *, variant=None, configuration=None, qids=None):
    """R11: allow Unix dev calls; test calls require a freeze and explicit opt-in.
    """
    if forum == "unix" and split == "dev":
        return True
    if not is_frozen():
        raise PermissionError(f"LLM calls on {forum}/{split} refused: configuration not frozen (R11)")
    from src.freeze import validate_release, verify_files
    frozen = validate_release(json.loads(FREEZE_FILE.read_text()), require_approved=True)
    if split != "test" or forum not in frozen["coverage"]:
        raise PermissionError("Unregistered LLM scope")
    if variant not in frozen["prompts"] or configuration != frozen["prompts"][variant]:
        raise PermissionError("Missing or changed frozen prompt configuration")
    if qids != frozen["coverage"][forum]["qids"]:
        raise PermissionError("LLM query coverage differs from the full test registration")
    verify_files(frozen, ROOT)
    if os.environ.get("ALLOW_TEST_LLM") != "1":
        raise PermissionError(f"LLM calls on {forum}/{split} refused: set ALLOW_TEST_LLM=1 explicitly")
    return True


def begin_test_run(system, forum, configuration, qids):
    """Canonical test runners must claim this shared slot before doing any work."""
    from src.freeze import reserve_run
    require_test_allowed(system, forum, configuration=configuration, qids=qids)
    if not is_frozen():
        raise PermissionError("Use the historical baseline entry point before freezing")
    return reserve_run(json.loads(FREEZE_FILE.read_text()), system, forum, configuration, qids,
                       ROOT / "results/test_execution")
