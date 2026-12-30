"""CLI regression fixtures: synthetic files only, not actual benchmark results."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

SOURCE = Path(__file__).resolve().parent / "verify_results.py"

@pytest.fixture
def synthetic(tmp_path):
    shutil.copy2(SOURCE, tmp_path / "verify_results.py")
    for name in ("results", "repeat", "verification", "expected"):
        (tmp_path / name).mkdir()
    # The legacy verifier compares 34 outputs and expects 86 passing tests.
    for i in range(34):
        payload = json.dumps({"fixture": i})
        for folder in ("results", "repeat"):
            (tmp_path / folder / f"{i}.json").write_text(payload)
    junit = ET.Element("testsuite")
    for i in range(86):
        ET.SubElement(junit, "testcase", name=f"synthetic_{i}")
    ET.ElementTree(junit).write(tmp_path / "verification/junit.xml")
    return tmp_path

def run(root, args=(), env_extra=None):
    env = dict(os.environ)
    env.pop("PYTHONOPTIMIZE", None)
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, *args, str(root / "verify_results.py"),
         "--repeat", str(root / "repeat")],
        cwd=root, env=env, text=True, capture_output=True, timeout=30,
    )

def test_normal_valid_attestation(synthetic):
    proc = run(synthetic)
    assert proc.returncode == 0, proc.stderr
    attestation = json.loads((synthetic / "verification/attestation.json").read_text())
    assert attestation["tests"] == 86
    assert attestation["main_comparison_count"] == 34
    assert attestation["all_numerical_comparisons_passed"] is True

def corrupt(root, kind):
    if kind == "changed-json":
        (root / "repeat/0.json").write_text('{"fixture":999}')
    elif kind == "missing-repeat":
        (root / "repeat/0.json").unlink()
    elif kind == "junit-failure":
        xml = ET.parse(root / "verification/junit.xml")
        ET.SubElement(xml.getroot()[0], "failure", message="synthetic failure")
        xml.write(root / "verification/junit.xml")
    elif kind == "junit-count":
        path = root / "verification/junit.xml"
        xml = ET.parse(path)
        xml.getroot().remove(xml.getroot()[0])
        xml.write(path)

@pytest.mark.parametrize("kind",["changed-json","missing-repeat","junit-failure","junit-count"])
def test_normal_rejects_corruption(synthetic, kind):
    corrupt(synthetic, kind)
    proc = run(synthetic)
    assert proc.returncode != 0
    assert not (synthetic / "verification/attestation.json").exists()

@pytest.mark.parametrize("args,env_extra", [
    (("-O",),{}), (("-OO",),{}), ((),{"PYTHONOPTIMIZE":"1"}), ((),{"PYTHONOPTIMIZE":"2"}),
])
@pytest.mark.parametrize("kind",["valid","changed-json","missing-repeat","junit-failure","junit-count"])
def test_optimized_verification_fail_closed(synthetic, args, env_extra, kind):
    if kind != "valid":
        corrupt(synthetic, kind)
    proc = run(synthetic, args, env_extra)
    assert proc.returncode != 0, proc.stdout
    assert "Verification requires assertions enabled" in proc.stderr
    assert not (synthetic / "verification/attestation.json").exists()

def test_optimized_failure_does_not_overwrite_an_existing_attestation(synthetic):
    path = synthetic / "verification/attestation.json"
    old = b'{"synthetic_previous_attestation":true}'
    path.write_bytes(old)
    proc = run(synthetic, ("-O",))
    assert proc.returncode != 0
    assert path.read_bytes() == old
