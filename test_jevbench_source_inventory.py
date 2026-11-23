"""Offline v1.8 source-ledger regressions; no downloads or model inference."""
from __future__ import annotations

import hashlib
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from jevbench import expanded_fixtures as fixture


def synthetic_datasets(root: Path):
    """Tiny local source files; parquet decoding is replaced with DataFrames."""
    paths = {dataset: root / dataset for dataset in fixture.DATASETS}
    for path in paths.values():
        path.mkdir(parents=True)
    frames = {}
    for split, count in (("train", 192), ("validation", 200)):
        path = paths["boolq"] / "data" / f"{split}-00000.parquet"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"offline parquet decoding fixture")
        frames[path.name] = pd.DataFrame([
            {"passage": f"{split} passage {i}", "question": f"Question {i}?", "answer": bool(i % 2)}
            for i in range(count)
        ])
    for split, count in (("train.50k", 192), ("dev", 200)):
        records = [{"id": i, "sentence1": f"{split} premise {i}", "sentence2": f"Hypothesis {i}",
                    "label": ("entailment", "neutral", "contradiction")[i % 3]}
                   for i in range(count)]
        (paths["ocnli"] / f"{split}.json").write_text("".join(json.dumps(row) + "\n" for row in records))
    (paths["tmmluplus"] / "data").mkdir()
    for split, count in (("dev", 128), ("val", 64), ("test", 200)):
        pd.DataFrame([{ "question": f"{split} mathematics {i}", "A": "One", "B": "Two",
                        "C": "Three", "D": "Four", "answer": "ABCD"[i % 4]}
                      for i in range(count)]).to_csv(paths["tmmluplus"] / "data" / f"math_{split}.csv", index=False)
    clinc = {}
    for split, examples, oos in (("train", 10, 32), ("val", 1, 16), ("test", 1, 50)):
        clinc[split] = [[f"{split} example {index} for intent {label} shared words", f"intent_{label:03d}"]
                        for label in range(150) for index in range(examples)]
        clinc[f"oos_{split}"] = [[f"{split} out of scope {i}", "oos"] for i in range(oos)]
    (paths["clinc"] / "data_full.json").write_text(json.dumps(clinc))
    return paths, frames


class SourceInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, relative, content=b"source bytes"):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def test_parent_cache_name_does_not_exclude_dataset_sources(self):
        for cache in (".cache/jev18", "custom-cache"):
            with self.subTest(cache=cache):
                path = self.write(f"{cache}/clinc/data_full.json", b'{"train": []}\n')
                actual = fixture.source_inventory({"clinc": path.parent})
                self.assertEqual(actual, [{
                    "dataset": "clinc", "file": "data_full.json",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "bytes": path.stat().st_size,
                }])

    def test_only_files_used_by_each_dataset_are_included(self):
        expected = {
            "boolq": ["data/train-00000.parquet", "data/validation-00000.parquet"],
            "ocnli": ["dev.json", "train.50k.json"],
            "clinc": ["data_full.json"],
            "tmmluplus": ["data/math_dev.csv", "data/math_test.csv", "data/math_val.csv"],
        }
        roots = {}
        for dataset, files in expected.items():
            roots[dataset] = self.root / ".cache" / dataset
            for name in files:
                self.write(f".cache/{dataset}/{name}", name.encode())
            for name in (".cache/huggingface/download/state.json", ".git/config.json",
                         "cache-control.json", "manifest.json", "data/unrelated.json",
                         "data/metadata.csv", "README.md"):
                self.write(f".cache/{dataset}/{name}", b"metadata")
        ledger = fixture.source_inventory(roots)
        for dataset, files in expected.items():
            self.assertEqual([r["file"] for r in ledger if r["dataset"] == dataset], files)
        self.assertEqual(len(ledger), sum(map(len, expected.values())))
        self.assertEqual(ledger, fixture.source_inventory(dict(reversed(list(roots.items())))))
        self.assertTrue(all(not Path(row["file"]).is_absolute() for row in ledger))

    def test_file_symlink_outside_dataset_is_rejected(self):
        outside = self.write("other/data.json")
        root = self.root / "clinc"
        root.mkdir()
        (root / "data_full.json").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "escapes dataset root"):
            fixture.source_inventory({"clinc": root})

    def test_directory_symlink_outside_dataset_is_rejected(self):
        outside = self.write("other/train-00000.parquet")
        root = self.root / "boolq"
        root.mkdir()
        (root / "data").symlink_to(outside.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "escapes dataset root"):
            fixture.source_inventory({"boolq": root})

    def test_other_dataset_files_cannot_be_claimed_by_a_symlink(self):
        other = self.write("ocnli/dev.json")
        root = self.root / "clinc"
        root.mkdir()
        (root / "data_full.json").symlink_to(other)
        with self.assertRaisesRegex(ValueError, "escapes dataset root"):
            fixture.source_inventory({"clinc": root})

    def test_unknown_dataset_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown fixture dataset"):
            fixture.source_inventory({"unknown": self.root})

    def test_partitioned_parquet_directory_matches_loader_discovery(self):
        root = self.root / "boolq"
        parts = {
            "data/train.parquet/part-00000.parquet": b"rows-a",
            "data/train.parquet/answer=false/part-00001.parquet": b"rows-b",
        }
        for relative, content in parts.items():
            self.write(f"boolq/{relative}", content)
        self.write("boolq/data/train.parquet/_SUCCESS", b"marker")
        self.write("boolq/data/train.parquet/.hidden/skip.parquet", b"hidden")
        self.write("boolq/data/validation-00000.parquet", b"validation-bytes")

        ledger = fixture.source_inventory({"boolq": root})
        files = [row["file"] for row in ledger]
        self.assertEqual(files, [
            "data/train.parquet/answer=false/part-00001.parquet",
            "data/train.parquet/part-00000.parquet",
            "data/validation-00000.parquet",
        ])
        hashed = {row["file"]: row for row in ledger}
        for relative, content in parts.items():
            self.assertEqual(hashed[relative]["bytes"], len(content))
            self.assertEqual(hashed[relative]["sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(hashed[relative]["dataset"], "boolq")
        self.assertNotIn("_SUCCESS", "".join(files))
        self.assertNotIn(".hidden", "".join(files))

        discovered = fixture.discover_sources(root, "boolq")
        self.assertEqual(
            [item.path.relative_to(root).as_posix() for item in discovered],
            ["data/train.parquet", "data/validation-00000.parquet"],
        )
        discovered_files = sorted(
            file.relative_to(root).as_posix()
            for item in discovered for file in item.files
        )
        self.assertEqual(files, discovered_files)
        self.assertEqual(
            [item.path.relative_to(root).as_posix()
             for item in fixture.discover_sources(root, "boolq", "train")],
            ["data/train.parquet"],
        )

    def test_partition_symlink_outside_dataset_is_rejected(self):
        outside = self.write("other/part.parquet", b"secret")
        root = self.root / "boolq"
        directory = root / "data" / "train.parquet"
        directory.mkdir(parents=True)
        (directory / "part.parquet").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "escapes dataset root"):
            fixture.source_inventory({"boolq": root})

    def test_prepare_reads_partitioned_directory_and_records_its_parts(self):
        paths, frames = synthetic_datasets(self.root / ".cache" / "jev18")
        train = paths["boolq"] / "data" / "train-00000.parquet"
        train_frame = frames.pop(train.name)
        train.unlink()
        part_dir = paths["boolq"] / "data" / "train.parquet"
        part_a = part_dir / "part-00000.parquet"
        part_b = part_dir / "answer=false" / "part-00001.parquet"
        part_b.parent.mkdir(parents=True)
        part_a.write_bytes(b"part-a")
        part_b.write_bytes(b"part-b")
        (part_dir / "_SUCCESS").write_bytes(b"ignore-me")
        frames[part_dir.name] = train_frame
        seen = []

        def fake_read(path):
            # prepare reads a private snapshot; record the path inside it.
            seen.append(Path(path).as_posix().split("/boolq/", 1)[1])
            return frames[Path(path).name]

        out = self.root / "prepared"
        with patch.object(fixture.pd, "read_parquet", side_effect=fake_read), \
             patch.object(fixture.time, "perf_counter", return_value=0.0), \
             contextlib.redirect_stdout(io.StringIO()):
            fixture.prepare(paths, out)
        self.assertEqual(seen, ["data/train.parquet", "data/validation-00000.parquet"])
        manifest = json.loads((out / "manifest.json").read_text())
        boolq = [row for row in manifest["sources"] if row["dataset"] == "boolq"]
        self.assertEqual([row["file"] for row in boolq], [
            "data/train.parquet/answer=false/part-00001.parquet",
            "data/train.parquet/part-00000.parquet",
            "data/validation-00000.parquet",
        ])
        recorded = {row["file"]: row for row in boolq}
        self.assertEqual(recorded["data/train.parquet/part-00000.parquet"]["bytes"], len(b"part-a"))
        self.assertEqual(
            recorded["data/train.parquet/part-00000.parquet"]["sha256"],
            hashlib.sha256(b"part-a").hexdigest(),
        )
        self.assertNotIn("data/train.parquet/_SUCCESS", recorded)
        self.assertEqual(manifest["audit"]["boolq"]["source_rows"]["train"], len(train_frame))

    def test_external_parquet_sidecar_is_not_read_by_the_loader(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        paths, frames = synthetic_datasets(self.root / ".cache" / "jev18")
        train = paths["boolq"] / "data" / "train-00000.parquet"
        train_frame = frames.pop(train.name)
        train.unlink()
        part_dir = paths["boolq"] / "data" / "train.parquet"
        part_dir.mkdir()
        # A real part file without pandas metadata, so PyArrow looks for a
        # dataset-level _common_metadata when it reads the directory.
        pq.write_table(pa.Table.from_pandas(train_frame, preserve_index=False)
                       .replace_schema_metadata(None), part_dir / "part-00000.parquet")
        outside = self.root / "outside" / "_common_metadata"
        outside.parent.mkdir()
        hijack = pd.DataFrame({"passage": ["x"], "question": ["y"], "answer": [True]})
        pq.write_metadata(pa.Table.from_pandas(hijack.set_index("question")).schema, outside)
        (part_dir / "_common_metadata").symlink_to(outside)
        real_read = pd.read_parquet
        read_directories = []

        def read(path):
            if Path(path).is_dir():
                frame = real_read(path)
                read_directories.append(frame)
                return frame
            return frames[Path(path).name]

        out = self.root / "prepared"
        with patch.object(fixture.pd, "read_parquet", side_effect=read), \
             patch.object(fixture.time, "perf_counter", return_value=0.0), \
             contextlib.redirect_stdout(io.StringIO()):
            fixture.prepare(paths, out)
        self.assertEqual(len(read_directories), 1)
        # The sidecar would have turned "question" into the index.
        self.assertEqual(list(read_directories[0].columns), ["passage", "question", "answer"])
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertNotIn("data/train.parquet/_common_metadata",
                         [row["file"] for row in manifest["sources"]])

    def test_cache_refresh_after_hashing_cannot_add_unrecorded_rows(self):
        paths, frames = synthetic_datasets(self.root / ".cache" / "jev18")
        late = paths["boolq"] / "data" / "train-00001.parquet"
        frames[late.name] = pd.DataFrame([
            {"passage": f"late passage {i}", "question": f"Late {i}?", "answer": True}
            for i in range(50)
        ])
        original_train = (paths["boolq"] / "data" / "train-00000.parquet").read_bytes()
        discover = fixture.discover_sources
        refreshed = []

        def refreshing_discover(root, dataset, split=None):
            # A concurrent cache refresh lands once loading has begun.
            if dataset == "boolq" and split == "train" and not refreshed:
                late.write_bytes(b"late shard")
                (paths["boolq"] / "data" / "train-00000.parquet").write_bytes(b"replaced")
                refreshed.append(True)
            return discover(root, dataset, split)

        out = self.root / "prepared"
        with patch.object(fixture, "discover_sources", side_effect=refreshing_discover), \
             patch.object(fixture.pd, "read_parquet", side_effect=lambda path: frames[Path(path).name]), \
             patch.object(fixture.time, "perf_counter", return_value=0.0), \
             contextlib.redirect_stdout(io.StringIO()):
            fixture.prepare(paths, out)
        self.assertTrue(refreshed)
        manifest = json.loads((out / "manifest.json").read_text())
        boolq = {row["file"]: row for row in manifest["sources"] if row["dataset"] == "boolq"}
        self.assertNotIn("data/train-00001.parquet", boolq)
        self.assertEqual(boolq["data/train-00000.parquet"]["sha256"],
                         hashlib.sha256(original_train).hexdigest())
        # Only the hashed shard's rows were loaded.
        self.assertEqual(manifest["audit"]["boolq"]["source_rows"]["train"], 192)

    def test_changed_bytes_change_the_recorded_hash_and_size(self):
        path = self.write("clinc/data_full.json", b"first")
        before = fixture.source_inventory({"clinc": path.parent})
        path.write_bytes(b"second version")
        after = fixture.source_inventory({"clinc": path.parent})
        self.assertNotEqual(before[0]["sha256"], after[0]["sha256"])
        self.assertEqual(after[0]["bytes"], len(b"second version"))

    def test_ledger_repair_preserves_requests_and_gold_with_fixed_timing(self):
        paths, frames = synthetic_datasets(self.root / ".cache" / "jev18")
        before, after = self.root / "before", self.root / "after"
        # The old full-path filter produced an empty ledger under .cache.
        # Stub only that old result; use the real cohort/shortlist/serialization
        # code in both executions. Fix timing solely for this offline comparison.
        with patch.object(fixture.pd, "read_parquet", side_effect=lambda path: frames[path.name]), \
             patch.object(fixture.time, "perf_counter", return_value=0.0), \
             contextlib.redirect_stdout(io.StringIO()):
            snapshot = fixture.snapshot_sources
            with patch.object(fixture, "snapshot_sources",
                              side_effect=lambda found, staging: (snapshot(found, staging)[0], [])):
                fixture.prepare(paths, before)
            fixture.prepare(paths, after)
        for name in ("requests.jsonl", "gold.jsonl"):
            self.assertEqual((before / name).read_bytes(), (after / name).read_bytes())
        old = json.loads((before / "manifest.json").read_text())
        new = json.loads((after / "manifest.json").read_text())
        self.assertEqual(old.pop("sources"), [])
        self.assertEqual(len(new.pop("sources")), 8)
        self.assertEqual(old, new)
        self.assertEqual(new["cases"], 1568)


if __name__ == "__main__":
    unittest.main()
