"""Reviewable configuration seals and fail-closed, one-shot test reservations.

A digest detects accidental changes; it is not a digital signature or spending
authorization. Only a separately approved release may have status 'approved'.
"""
import hashlib
import json
from pathlib import Path

from src.statistical_plan import comparison_registry


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def seal(payload, status="draft", approval=None):
    return {"schema_version": 1, "status": status, "approval": approval,
            "payload": payload, "payload_sha256": digest(payload)}


def validate_release(release, require_approved=False):
    if release.get("schema_version") != 1 or release.get("status") not in ("draft", "approved"):
        raise ValueError("Unsupported freeze schema or status")
    if require_approved and (release["status"] != "approved" or not release.get("approval")):
        raise PermissionError("A draft cannot authorize test execution")
    payload = release["payload"]
    if digest(payload) != release["payload_sha256"]:
        raise ValueError("Frozen payload digest mismatch")
    if payload["protocol"] != "v4" or set(payload["coverage"]) != {"unix", "android"}:
        raise ValueError("Unexpected protocol or forum scope")
    for forum, count in (("unix", 981), ("android", 1010)):
        item = payload["coverage"][forum]
        if item["split"] != "test" or len(item["qids"]) != count or len(set(item["qids"])) != count:
            raise ValueError("Incomplete or duplicate full-test query coverage")
        if item["qids"] != sorted(item["qids"], key=int) or digest(item["qids"]) != item["qids_sha256"]:
            raise ValueError("Query order or fingerprint changed")
    systems = payload["systems"]
    if not systems or any(digest(v["configuration"]) != v["configuration_sha256"] for v in systems.values()):
        raise ValueError("System configuration fingerprint changed")
    registry = [r for r in comparison_registry(payload["statistical_plan"]) if r["family"] != "D1"]
    expected = [{"id": r["id"], "family": r["family"],
                 "baseline": payload["bindings"].get(r["baseline"], r["baseline"]),
                 "candidate": payload["bindings"].get(r["candidate"], r["candidate"])} for r in registry]
    if len(expected) != 65 or payload["comparisons"] != expected:
        raise ValueError("The complete H1-H4 comparison registry must be bound exactly")
    if any(r[side] not in systems for r in expected for side in ("baseline", "candidate")):
        raise ValueError("A required comparison system is missing")
    if any(value not in systems for value in payload["bindings"].values()):
        raise ValueError("A selected role has no registered system")
    for item in systems.values():
        if any(dep not in systems for dep in item["configuration"].get("dependencies", [])):
            raise ValueError("Missing system dependency")
    return payload


def verify_files(payload, root):
    root = Path(root).resolve()
    for relative, expected in payload["required_files_sha256"].items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Expected a project-relative artifact path")
        if file_digest(root / relative) != expected:
            raise ValueError(f"Frozen source or input changed: {relative}")


def authorize(release, system, forum, configuration, qids):
    payload = validate_release(release, require_approved=True)
    if forum not in payload["coverage"] or system not in payload["systems"]:
        raise PermissionError("Unregistered system or forum")
    if configuration != payload["systems"][system]["configuration"]:
        raise PermissionError("Runtime configuration differs from the approved binding")
    if qids != payload["coverage"][forum]["qids"]:
        raise PermissionError("A test run must cover the entire frozen query list in order")
    return payload


def reserve_run(release, system, forum, configuration, qids, ledger):
    """An interrupted or completed claim is permanent; recovery needs explicit review."""
    authorize(release, system, forum, configuration, qids)
    # Do not include configuration in the slot key: changing it cannot enable a rerun.
    slot = Path(ledger) / digest({"system": system, "forum": forum, "split": "test"})
    slot.parent.mkdir(parents=True, exist_ok=True)
    slot.mkdir(exist_ok=False)
    claim = {"system": system, "forum": forum, "split": "test",
             "payload_sha256": release["payload_sha256"],
             "configuration_sha256": digest(configuration), "qids_sha256": digest(qids)}
    with (slot / "claim.json").open("x") as stream:
        json.dump(claim, stream, indent=2)
    return slot


def complete_run(slot, artifact):
    """Write a receipt only after the caller has validated the full output."""
    slot, artifact = Path(slot), Path(artifact)
    claim = json.loads((slot / "claim.json").read_text())
    with (slot / "completed.json").open("x") as stream:
        json.dump({**claim, "artifact": str(artifact.resolve()),
                   "artifact_sha256": file_digest(artifact)}, stream, indent=2)
