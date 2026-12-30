"""Synthetic end-to-end tests for the independent reader's shard inventory."""
import json
import pathlib
import subprocess
import sys

import pytest
import verify_jevbench as reader


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def evidence(tmp_path):
    fixture = tmp_path / "fixture"
    gold = tmp_path / "evaluation"
    incoming = tmp_path / "incoming"
    fixture.mkdir()
    gold.mkdir()
    requests, labels = [], []
    per_shard = [[] for _ in range(12)]
    for d, dataset in enumerate(reader.DATASETS):
        for i in range(80):
            role = "test" if i < 32 else "fit" if i < 64 else "dev"
            rid = f"{dataset}:{i}"
            req = {"id": rid, "options": [{"id": "a"}, {"id": "b"}]}
            row = {"request": req, "sha256": reader.digest(req), "role": role, "dataset": dataset}
            requests.append(row)
            labels.append({"id": rid, "label": "a", "role": role, "dataset": dataset})
            score = {"id": rid, "option_ids": ["a", "b"], "probabilities": [0.7, 0.3],
                     "backbone_calls": 1, "decode_steps": 0, "total_ms": 12.0, "input_tokens_sum": 4}
            record = {"kind": "primary", "role": role, "dataset": dataset,
                      "request_sha256": row["sha256"], "score": score}
            shard = (d * 80 + i) % 12
            per_shard[shard].append(record)
            if i < 4:
                per_shard[shard].append(dict(record, kind="reverse"))
            if i < 2:
                per_shard[shard].append(dict(record, kind="repeat"))
    write_jsonl(fixture / "requests.jsonl", requests)
    write_json(fixture / "manifest.json", {"cases": len(requests), "requests_sha256": reader.sha256_file(fixture / "requests.jsonl")})
    write_jsonl(gold / "gold.jsonl", labels)
    write_json(gold / "manifest.json", {"gold_sha256": reader.sha256_file(gold / "gold.jsonl")})
    for shard in range(12):
        for model in reader.MODELS:
            root = incoming / f"jev16-shard-{shard}-synthetic" / "results" / model
            root.mkdir(parents=True)
            write_jsonl(root / "predictions.jsonl", per_shard[shard])
            write_json(root / "provenance.json", {"model": model, "shard": shard})
            write_json(root / "SHA256.json", {name: reader.sha256_file(root / name)
                       for name in ("predictions.jsonl", "provenance.json")})
    return incoming, fixture, gold, tmp_path / "out"


def invoke(evidence):
    incoming, fixture, gold, out = evidence
    return subprocess.run([sys.executable, str(pathlib.Path(reader.__file__).resolve()),
                           "--incoming", str(incoming), "--fixture", str(fixture),
                           "--evaluation", str(gold), "--out", str(out)], capture_output=True, text=True)


def test_complete_shard_inventory_preserves_full_summary(evidence):
    result = invoke(evidence)
    assert result.returncode == 0, result.stderr
    report = json.loads((evidence[3] / "independent_native.json").read_text())
    assert report["primary_records"] == 960 and report["probe_records"] == 72
    assert len(report["summary"]) == 15
    assert all(r["n"] == (128 if r["dataset"] == "ALL" else 32) for r in report["summary"])


@pytest.mark.parametrize("kind", [
    "missing_inventory", "missing_prediction_entry", "missing_provenance_entry", "changed_prediction",
    "changed_provenance", "missing_provenance", "invalid_json", "not_map", "bad_digest",
    "nested_entry", "missing_extra", "changed_extra", "symlink_prediction",
])
def test_bad_shard_inventory_refuses_metrics(evidence, kind):
    # Make the last shard/model fail: every earlier shard must not allow a partial success.
    root = evidence[0] / "jev16-shard-9-synthetic" / "results" / reader.MODELS[-1]
    inv = root / "SHA256.json"
    checks = json.loads(inv.read_text())
    if kind == "missing_inventory":
        inv.unlink()
    elif kind == "missing_prediction_entry":
        del checks["predictions.jsonl"]
        write_json(inv, checks)
    elif kind == "missing_provenance_entry":
        del checks["provenance.json"]
        write_json(inv, checks)
    elif kind == "changed_prediction":
        p = root / "predictions.jsonl"
        p.write_text(p.read_text().replace("[0.7, 0.3]", "[0.3, 0.7]", 1))
    elif kind == "changed_provenance":
        write_json(root / "provenance.json", {"changed": True})
    elif kind == "missing_provenance":
        (root / "provenance.json").unlink()
    elif kind == "invalid_json":
        inv.write_text("{")
    elif kind == "not_map":
        write_json(inv, [])
    elif kind == "bad_digest":
        checks["predictions.jsonl"] = "bad"
        write_json(inv, checks)
    elif kind == "nested_entry":
        checks["../not-an-artifact"] = "bad"
        write_json(inv, checks)
    elif kind in ("missing_extra", "changed_extra"):
        checks["other.txt"] = "0" * 64
        write_json(inv, checks)
        if kind == "changed_extra":
            (root / "other.txt").write_text("extra")
    elif kind == "symlink_prediction":
        p = root / "predictions.jsonl"
        backup = root / "copied.jsonl"
        p.rename(backup)
        p.symlink_to(backup.name)
    result = invoke(evidence)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "invalid shard digest inventory" in result.stderr and "Traceback" not in result.stderr
    assert not (evidence[3] / "independent_native.json").exists()
