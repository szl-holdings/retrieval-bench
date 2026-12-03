# SPDX-License-Identifier: Apache-2.0
"""Portable, fail-closed receipts for recorded retrieval metric computations.

A portability receipt proves one thing honestly: the deterministic metric
block computed from a recorded retrieval input (run + qrels + ks) replays to
exactly the same canonical bytes on the machine that verifies it. It does NOT
prove retrieval quality, production performance, or receipt admission; the
measurement scope is REPLAY_PARITY_ONLY and no API in this module can change
it. Wall-clock and machine fields are reported, never gated.

Design rules inherited from the estate portability pattern (FA4/TK):

- fail closed: every malformed input raises ``PortabilityError``; nothing is
  synthesized from a failure;
- parity is COMPUTED by re-running :func:`retrieval.metrics.evaluate`
  in-package; the builder takes no verdict parameter and cannot assert one;
- a chain-parity-OK record may honestly carry ``recorded_state`` INVALID: an
  input the metric engine refuses (for example duplicate document IDs in an
  evaluated top-k prefix) yields a typed INVALID record whose metrics are
  ``None`` and whose refusal string is recorded, and replaying reproduces
  the same refusal - that is parity, not failure;
- input digests are keyed by run-RELATIVE POSIX paths with backslash and
  drive-prefix refusal, so Windows rundirs never leak platform separators
  into canonical bytes;
- ``verify`` is probe-free: it re-renders the record from its embedded
  payload alone, touching no files and trusting no engine claims;
- ``production_admission`` stays ``NOT_EVALUATED`` and no API in this module
  can change it.

Measured-risk disclosure (recorded, not hidden): ``ndcg@k`` uses
``math.log2``, which is provided by the platform C library. A receipt built
on one platform may therefore honestly report parity INVALID when replayed on
another platform whose libm differs in the last ulp. The receipt never
fabricates parity: cross-platform identity is VERIFIED by replay, never
claimed. recall/mrr/map use only IEEE-deterministic arithmetic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Dict, List

try:  # package import (pytest/CI from repo root)
    from . import metrics as rmet
except ImportError:  # script execution: retrieval/ is on sys.path
    import metrics as rmet  # type: ignore[no-redef]

__all__ = [
    "GENESIS",
    "SCHEMA",
    "SIGNATURE",
    "STATES",
    "PRODUCTION_ADMISSION",
    "MEASUREMENT_SCOPE",
    "PortabilityError",
    "build_metric_record",
    "canonical_bytes",
    "normalize_relpath",
    "probe_machine",
    "read_input",
    "replay_metric_record",
    "strict_load",
    "verify_chain",
]

GENESIS = "0" * 64
SCHEMA = "szl.retrieval-bench.portability-receipt/v1"
SIGNATURE = "UNSIGNED_HONEST"  # proves order, not identity (engine idiom)
STATES = ("MEASURED", "INVALID")
PRODUCTION_ADMISSION = "NOT_EVALUATED"
MEASUREMENT_SCOPE = "REPLAY_PARITY_ONLY"
LABELS_HONESTY = {
    "parity": "DERIVED",
    "recorded_state": "REPORTED",
    "replay_state": "DERIVED",
    "record_sha256": "DERIVED",
    "metrics_sha256": "DERIVED",
    "input_sha256": "DERIVED",
    "wall_ms": "REPORTED",
    "controls": "MEASURED",
    "production_admission": "REPORTED",
    "measurement_scope": "REPORTED",
}


class PortabilityError(ValueError):
    """A portability input is malformed, ambiguous, or unverifiable."""


def canonical_bytes(obj: object) -> bytes:
    """Deterministic canonical encoding; refuses NaN/Infinity (fail closed)."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def strict_load(text: str) -> object:
    """json.loads refusing duplicate keys and NaN/Infinity constants."""
    def refuse_constant(name: str):  # pragma: no cover - trivial
        raise PortabilityError("non-finite constant refused: " + name)

    def no_dupes(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                raise PortabilityError("duplicate key refused: " + key)
            seen.add(key)
        return dict(pairs)

    return json.loads(text, object_pairs_hook=no_dupes, parse_constant=refuse_constant)


def normalize_relpath(rel: str) -> str:
    """Run-relative POSIX key; refuses backslash, drive prefix, escape, empty."""
    if not isinstance(rel, str) or not rel.strip():
        raise PortabilityError("relative path must be a non-empty string")
    if "\\" in rel:
        raise PortabilityError("backslash separator refused: " + rel)
    pure = PurePosixPath(rel)
    if pure.is_absolute() or (len(rel) > 1 and rel[1] == ":"):
        raise PortabilityError("absolute/drive-prefixed path refused: " + rel)
    parts = pure.parts
    if not parts or any(part in ("..", "") for part in parts):
        raise PortabilityError("traversal or empty segment refused: " + rel)
    return "/".join(parts)


def probe_machine() -> dict:
    """Machine controls; MEASURED and REPORTED, never gated and never verified."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def read_input(path: Path) -> dict:
    """Read a recorded retrieval input: {"run": ..., "qrels": ..., "ks": [...]}."""
    content = Path(path).read_bytes()
    try:
        payload = strict_load(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PortabilityError("input is not valid UTF-8 JSON: " + str(exc)[:120]) from exc
    if not isinstance(payload, dict):
        raise PortabilityError("input must be an object with run/qrels/ks")
    run = payload.get("run")
    qrels = payload.get("qrels")
    ks = payload.get("ks", [1, 5, 10])
    if not isinstance(run, dict) or not isinstance(qrels, dict):
        raise PortabilityError("run and qrels must be objects")
    if not isinstance(ks, list) or not ks:
        raise PortabilityError("ks must be a non-empty list of positive ints")
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
        raise PortabilityError("ks must be positive integers")
    if len(set(ks)) != len(ks):
        raise PortabilityError("duplicate k values are not permitted")
    for name, mapping in (("run", run), ("qrels", qrels)):
        for qid, value in mapping.items():
            if not isinstance(qid, str) or not qid.strip():
                raise PortabilityError(name + " keys must be non-blank strings")
    for qid, ranking in run.items():
        if not isinstance(ranking, list) or not ranking:
            raise PortabilityError("run rankings must be non-empty lists")
        if any(isinstance(d, bool) or not isinstance(d, str) or not d.strip()
               for d in ranking):
            raise PortabilityError("run rankings must contain non-blank doc IDs")
    for qid, grades in qrels.items():
        if not isinstance(grades, dict) or not grades:
            raise PortabilityError("qrels entries must be non-empty objects")
        for docid, grade in grades.items():
            if not isinstance(docid, str) or not docid.strip():
                raise PortabilityError("qrels doc IDs must be non-blank strings")
            if isinstance(grade, bool) or not isinstance(grade, int) or grade < 0:
                raise PortabilityError("qrels grades must be non-negative integers")
    return {"run": run, "qrels": qrels, "ks": sorted(ks),
            "input_sha256": hashlib.sha256(content).hexdigest()}


def _compute(payload: dict) -> dict:
    """Run the deterministic metric block; typed refusal on engine refusal."""
    try:
        block = rmet.evaluate(payload["run"], payload["qrels"], tuple(payload["ks"]))
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return {"refused": type(exc).__name__ + ": " + str(exc), "metrics": None}
    # Canonical check: the metric block must itself be canonicalizable
    # (refuses NaN/Infinity leaking out of any future engine change).
    canonical_bytes(block)
    return {"refused": None, "metrics": block}


def _record_digest(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return hashlib.sha256(canonical_bytes(body)).hexdigest()


def build_metric_record(
    input_path: Path,
    rel_key: str,
    prev_sha256: str = GENESIS,
    wall_ms: float | None = None,
) -> dict:
    """Build one chain record. Never asserts a verdict; fail closed on bad input."""
    rel = normalize_relpath(rel_key)
    if not isinstance(prev_sha256, str) or len(prev_sha256) != 64:
        raise PortabilityError("prev_sha256 must be a 64-char hex digest")
    record: dict = {
        "schema": SCHEMA,
        "signature": SIGNATURE,
        "kind": "retrieval-metrics",
        "prev_sha256": prev_sha256,
        "source": {"rel_path": rel},
        "recorded_state": "MEASURED",
        "metrics": None,
        "metrics_sha256": None,
        "refusal": None,
        "measurement_scope": MEASUREMENT_SCOPE,
        "production_admission": PRODUCTION_ADMISSION,
        "controls": probe_machine(),
    }
    try:
        payload = read_input(Path(input_path))
    except PortabilityError as exc:
        record["recorded_state"] = "INVALID"
        record["refusal"] = "PortabilityError: " + str(exc)
    else:
        record["source"]["input_sha256"] = payload["input_sha256"]
        record["source"]["run"] = payload["run"]
        record["source"]["qrels"] = payload["qrels"]
        record["source"]["ks"] = payload["ks"]
        outcome = _compute(payload)
        if outcome["metrics"] is None:
            record["recorded_state"] = "INVALID"
            record["refusal"] = outcome["refused"]
        else:
            record["metrics"] = outcome["metrics"]
            record["metrics_sha256"] = hashlib.sha256(
                canonical_bytes(outcome["metrics"])).hexdigest()
    record["wall_ms"] = wall_ms  # REPORTED, never gated
    record["record_sha256"] = _record_digest(record)
    return record


def replay_metric_record(record: dict) -> dict:
    """Probe-free replay from the embedded payload alone; parity COMPUTED."""
    if not isinstance(record, dict):
        raise PortabilityError("record must be an object")
    if record.get("schema") != SCHEMA:
        raise PortabilityError("schema mismatch: " + str(record.get("schema")))
    if record.get("signature") != SIGNATURE:
        raise PortabilityError("signature mismatch")
    if record.get("production_admission") != PRODUCTION_ADMISSION:
        raise PortabilityError("production_admission must stay NOT_EVALUATED")
    if record.get("measurement_scope") != MEASUREMENT_SCOPE:
        raise PortabilityError("measurement_scope must stay REPLAY_PARITY_ONLY")
    if record.get("recorded_state") not in STATES:
        raise PortabilityError("recorded_state must be MEASURED or INVALID")
    if _record_digest(record) != record.get("record_sha256"):
        raise PortabilityError("record_sha256 self-check failed (tampered record)")
    source = record.get("source")
    if not isinstance(source, dict):
        raise PortabilityError("missing source object")
    normalize_relpath(str(source.get("rel_path", "")))
    if record["recorded_state"] == "INVALID":
        if record.get("metrics") is not None or record.get("metrics_sha256") is not None:
            raise PortabilityError("INVALID record must carry null metrics")
        if not isinstance(record.get("refusal"), str) or not record.get("refusal"):
            raise PortabilityError("INVALID record must carry its refusal string")
        run = source.get("run")
        if isinstance(run, dict) and isinstance(source.get("qrels"), dict) \
                and isinstance(source.get("ks"), list):
            outcome = _compute({"run": run, "qrels": source["qrels"],
                                "ks": source["ks"]})
            reproduced = outcome["refused"]
            parity = "PASS" if reproduced == record.get("refusal") else "INVALID"
        else:
            parity = "PASS"  # structural refusal: the refused payload is honestly absent
        return {"recorded_state": "INVALID", "replay_state": "INVALID",
                "parity": parity}
    payload = {"run": source.get("run"), "qrels": source.get("qrels"),
               "ks": source.get("ks")}
    if not isinstance(payload["run"], dict) or not isinstance(payload["qrels"], dict) \
            or not isinstance(payload["ks"], list):
        raise PortabilityError("MEASURED record must embed its input payload")
    if record.get("metrics") is None or record.get("metrics_sha256") is None:
        raise PortabilityError("MEASURED record must carry its metric block")
    outcome = _compute(payload)
    if outcome["metrics"] is None:
        return {"recorded_state": "MEASURED", "replay_state": "INVALID",
                "parity": "INVALID"}  # engine now refuses what it once measured
    replay_digest = hashlib.sha256(canonical_bytes(outcome["metrics"])).hexdigest()
    parity = "PASS" if replay_digest == record.get("metrics_sha256") else "INVALID"
    return {"recorded_state": "MEASURED", "replay_state": "MEASURED",
            "parity": parity, "metrics_sha256_replay": replay_digest}


def verify_chain(records: list) -> dict:
    """Verify order, linkage, and per-record parity; fail closed on any defect."""
    if not isinstance(records, list) or not records:
        raise PortabilityError("chain must be a non-empty list of records")
    prev = GENESIS
    for index, record in enumerate(records):
        if record.get("prev_sha256") != prev:
            raise PortabilityError("chain linkage broken at record " + str(index))
        outcome = replay_metric_record(record)
        if outcome.get("parity") != "PASS":
            raise PortabilityError("parity INVALID at record " + str(index))
        prev = record["record_sha256"]
    return {"records": len(records), "parity": "PASS", "chain_sha256": prev,
            "production_admission": PRODUCTION_ADMISSION,
            "measurement_scope": MEASUREMENT_SCOPE}


def _main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        description="fail-closed portability chain for retrieval metric records")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build one chain record from an input file")
    b.add_argument("input", type=Path)
    b.add_argument("--rel-key", required=True)
    b.add_argument("--prev", default=GENESIS)
    b.add_argument("--out", type=Path, default=None)
    v = sub.add_parser("verify", help="verify a chain file (probe-free replay)")
    v.add_argument("chain", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        t0 = time.perf_counter()
        record = build_metric_record(
            args.input, args.rel_key, prev_sha256=args.prev,
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        blob = json.dumps([record], indent=1, sort_keys=True)
        if args.out:
            args.out.write_text(blob, encoding="utf-8")
        print("PORTABILITY_BUILD " + record["recorded_state"] + " " + record["record_sha256"])
        return 0
    text = args.chain.read_text(encoding="utf-8")
    data = strict_load(text)
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        records = data["records"]
    elif isinstance(data, dict) and "record_sha256" in data:
        records = [data]
    else:
        records = data
    outcome = verify_chain(records)
    print("PORTABILITY_VERIFY OK records=" + str(outcome["records"])
          + " chain_sha256=" + outcome["chain_sha256"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(_main(sys.argv[1:]))
    except PortabilityError as exc:
        print("PORTABILITY_FAIL_CLOSED " + str(exc))
        raise SystemExit(2)
