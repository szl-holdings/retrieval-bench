"""Additive FA4/TK portability chain tests for retrieval metric records.

Offline, stdlib-only, pytest-style (runs from the repo root, where the
``retrieval`` package is importable, exactly like the other pytest-style
suites in this repo's CI). Every test is fail-closed: malformed input must
raise or yield a typed INVALID, never a synthesized PASS. No receipt
authorizes admission; the measurement scope stays REPLAY_PARITY_ONLY;
wall-clock and machine fields are never gated.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from retrieval import metrics as rmet
from retrieval import portability as port

REPO = Path(__file__).resolve().parents[1]

VALID = {
    "run": {"q1": ["d1", "d2", "d3"], "q2": ["d4"]},
    "qrels": {"q1": {"d1": 2, "d3": 1}, "q2": {"d4": 1}},
    "ks": [1, 2, 3],
}


def write_input(tmp: Path, payload) -> Path:
    path = tmp / "input.json"
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def build(tmp: Path, payload, rel="run/input.json", prev=port.GENESIS):
    return port.build_metric_record(write_input(tmp, payload), rel, prev_sha256=prev)


class TestCanonicalAndStrictLoad:
    def test_canonical_bytes_is_order_insensitive(self):
        assert port.canonical_bytes({"a": 1, "b": 2}) == port.canonical_bytes({"b": 2, "a": 1})

    def test_canonical_bytes_refuses_nan(self):
        with pytest.raises(ValueError):
            port.canonical_bytes({"x": float("nan")})

    def test_strict_load_refuses_duplicate_keys(self):
        with pytest.raises(port.PortabilityError):
            port.strict_load('{"a": 1, "a": 2}')

    @pytest.mark.parametrize("blob", ['{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'])
    def test_strict_load_refuses_non_finite(self, blob):
        with pytest.raises(port.PortabilityError):
            port.strict_load(blob)


class TestRelPath:
    def test_accepts_run_relative_posix(self):
        assert port.normalize_relpath("run/inputs/q1.json") == "run/inputs/q1.json"

    @pytest.mark.parametrize("bad", ["run\\input.json", "C:/input.json",
                                    "/input.json", "../input.json",
                                    "a/../b.json", "  "])
    def test_refuses_platform_and_escape_paths(self, bad):
        with pytest.raises(port.PortabilityError):
            port.normalize_relpath(bad)


class TestBuildReplay:
    def test_valid_input_measures_and_never_admits(self):
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), VALID)
        assert record["recorded_state"] == "MEASURED"
        assert record["production_admission"] == "NOT_EVALUATED"
        assert record["measurement_scope"] == "REPLAY_PARITY_ONLY"
        assert record["signature"] == "UNSIGNED_HONEST"
        assert record["metrics"] == rmet.evaluate(VALID["run"], VALID["qrels"], (1, 2, 3))

    def test_replay_parity_pass_on_untampered_record(self):
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), VALID)
        assert port.replay_metric_record(record)["parity"] == "PASS"

    def test_engine_refusal_yields_honest_invalid(self):
        dup = {"run": {"q1": ["d1", "d1"]}, "qrels": {"q1": {"d1": 1}}, "ks": [2]}
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), dup)
        assert record["recorded_state"] == "INVALID"
        assert record["metrics"] is None
        assert "duplicate document IDs" in record["refusal"]
        assert port.replay_metric_record(record)["parity"] == "PASS"  # refusal replays

    @pytest.mark.parametrize("payload", [
        {"run": "no", "qrels": {}, "ks": [1]},
        {"run": {}, "qrels": {}, "ks": []},
        {"run": {}, "qrels": {}, "ks": [0]},
        {"run": {}, "qrels": {}, "ks": [1, 1]},
        {"run": {}, "qrels": {}, "ks": [True]},
        {"run": {"q1": []}, "qrels": {"q1": {"d": 1}}, "ks": [1]},
        {"run": {"q1": ["d", 3]}, "qrels": {"q1": {"d": 1}}, "ks": [1]},
        {"run": {"q1": ["d"]}, "qrels": {"q1": {}}, "ks": [1]},
        {"run": {"q1": ["d"]}, "qrels": {"q1": {"d": True}}, "ks": [1]},
        {"run": {"q1": ["d"]}, "qrels": {"q1": {"d": -1}}, "ks": [1]},
        "[1, 2]",
        '{"run": {}, "qrels": {}, "ks": [1], "ks": [2]}',
    ])
    def test_structural_refusals_yield_invalid(self, payload):
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), payload)
        assert record["recorded_state"] == "INVALID", str(payload)
        assert record["metrics"] is None
        assert record["refusal"]
        assert port.replay_metric_record(record)["parity"] == "PASS"

    def test_replay_detects_tampered_payload(self):
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), VALID)
        record["source"]["run"]["q1"][0] = "dX"  # metric-relevant: drops a relevant doc from rank 1
        record["record_sha256"] = port._record_digest(record)
        assert port.replay_metric_record(record)["parity"] == "INVALID"

    def test_replay_detects_tampered_digest_without_resign(self):
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), VALID)
        record["metrics_sha256"] = "0" * 64
        with pytest.raises(port.PortabilityError):
            port.replay_metric_record(record)

    def test_replay_refuses_admission_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), VALID)
        record["production_admission"] = "ADMITTED"
        record["record_sha256"] = port._record_digest(record)
        with pytest.raises(port.PortabilityError):
            port.replay_metric_record(record)

    def test_replay_refuses_scope_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), VALID)
        record["measurement_scope"] = "PRODUCTION_CLAIM"
        record["record_sha256"] = port._record_digest(record)
        with pytest.raises(port.PortabilityError):
            port.replay_metric_record(record)

    def test_wall_ms_reported_never_gated(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            first = build(tmp, VALID)
            second = port.build_metric_record(
                write_input(tmp, VALID), "run/input2.json",
                prev_sha256=first["record_sha256"], wall_ms=42.5)
        assert second["wall_ms"] == 42.5
        assert port.replay_metric_record(second)["parity"] == "PASS"


class TestChain:
    def test_honest_chain_with_invalid_midlink_verifies(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            records = []
            prev = port.GENESIS
            for index, payload in enumerate((VALID,
                                             {"run": {"q1": ["d1", "d1"]},
                                              "qrels": {"q1": {"d1": 1}}, "ks": [2]},
                                             {"run": {"q2": ["d9"]},
                                              "qrels": {"q2": {"d9": 1}}, "ks": [1]})):
                rec = build(tmp, payload, "run/inv%d.json" % index, prev)
                records.append(rec)
                prev = rec["record_sha256"]
            outcome = port.verify_chain(records)
        assert outcome["records"] == 3
        assert outcome["parity"] == "PASS"
        assert outcome["chain_sha256"] == prev
        assert outcome["production_admission"] == "NOT_EVALUATED"
        assert outcome["measurement_scope"] == "REPLAY_PARITY_ONLY"

    def test_broken_linkage_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            a = build(tmp, VALID, "run/a.json")
            c = build(tmp, VALID, "run/c.json", "f" * 64)
        with pytest.raises(port.PortabilityError):
            port.verify_chain([a, c])

    @pytest.mark.parametrize("bad", [[], None, "not-a-list"])
    def test_non_chain_inputs_fail_closed(self, bad):
        with pytest.raises(port.PortabilityError):
            port.verify_chain(bad)


class TestCli:
    def invoke(self, *args, cwd=None):
        script = REPO / "retrieval" / "portability.py"
        return subprocess.run([sys.executable, str(script), *map(str, args)],
                              cwd=cwd or str(REPO), capture_output=True,
                              text=True, check=False)

    def test_build_verify_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            inv = write_input(tmp, VALID)
            out = tmp / "chain.json"
            built = self.invoke("build", inv, "--rel-key", "run/input.json",
                                "--out", out)
            assert built.returncode == 0, built.stdout + built.stderr
            assert "PORTABILITY_BUILD MEASURED" in built.stdout
            verified = self.invoke("verify", out)
            assert verified.returncode == 0, verified.stdout + verified.stderr
            assert "PORTABILITY_VERIFY OK records=1" in verified.stdout

    def test_build_fails_closed_on_bad_rel_key(self):
        with tempfile.TemporaryDirectory() as d:
            inv = write_input(Path(d), VALID)
            bad = self.invoke("build", inv, "--rel-key", "C:\\input.json")
        assert bad.returncode == 2
        assert "PORTABILITY_FAIL_CLOSED" in bad.stdout

    def test_verify_fails_closed_on_tampered_chain(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            inv = write_input(tmp, VALID)
            out = tmp / "chain.json"
            self.invoke("build", inv, "--rel-key", "run/input.json", "--out", out)
            data = json.loads(out.read_text(encoding="utf-8"))
            rec = data[0] if isinstance(data, list) else data
            rec["source"]["run"]["q1"][0] = "dX"  # metric-relevant tamper
            rec["record_sha256"] = port._record_digest(rec)
            out.write_text(json.dumps(data), encoding="utf-8")
            verify = self.invoke("verify", out)
        assert verify.returncode == 2
        assert "PORTABILITY_FAIL_CLOSED" in verify.stdout


class TestNoVerdict:
    def test_record_carries_no_verdict_or_pass_claim(self):
        with tempfile.TemporaryDirectory() as d:
            record = build(Path(d), VALID)
        blob = json.dumps(record)
        assert "verdict" not in blob
        assert '"PASS"' not in blob
        assert "NOT_EVALUATED" in blob
        assert "REPLAY_PARITY_ONLY" in blob

    def test_honesty_labels_cover_reported_fields(self):
        for field in ("parity", "recorded_state", "record_sha256", "metrics_sha256",
                      "wall_ms", "controls", "production_admission", "measurement_scope"):
            assert field in port.LABELS_HONESTY
