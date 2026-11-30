"""Offline source/metadata controls; no model, corpus, or checkpoint execution."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("origin_capsule", ROOT / "tokenizer/capsule.py")
capsule = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capsule)


class CapsuleTests(unittest.TestCase):
    def setUp(self):
        self.manifest = capsule.load_json(ROOT / "tokenizer/capsule.json")
        # Tiny synthetic tokenizer: all bytes, end token, and just two merges.
        symbols = sorted(capsule.byte_alphabet())
        self.vocab = {"<|end|>": 0, **{s: i + 1 for i, s in enumerate(symbols)}}
        self.vocab.update({"ab": 257, "abc": 258})
        self.merges = "#version: 0.2\na b\nab c\n"

    def test_retained_source_capsule_and_absent_artifacts(self):
        before = set(sys.modules)
        with patch.object(Path, "exists", return_value=False):
            report = capsule.validate_manifest(self.manifest)
        self.assertEqual(report["source_files"], 6)
        self.assertEqual((report["vocab_size"], report["merges"]), (8192, 7935))
        self.assertEqual(report["replay"], "BLOCKED")
        self.assertEqual(len(report["artifacts"]), 7)
        for artifact in report["artifacts"].values():
            self.assertEqual(artifact, {"status": "UNKNOWN", "presence": "ABSENT"})
        self.assertFalse({"torch", "numpy", "tokenizers", "model", "train"} & (set(sys.modules) - before))

    def test_synthetic_tokenizer_has_ordered_lineage(self):
        self.assertEqual(capsule.validate_tokenizer(self.vocab, self.merges, 259, 0), 2)

    def test_tokenizer_refuses_broken_ids_and_alphabet(self):
        for change in ("duplicate", "gap", "bool", "missing_byte", "end"):
            with self.subTest(change=change):
                vocab = self.vocab.copy()
                if change == "duplicate":
                    vocab["a"] = vocab["b"]
                elif change == "gap":
                    vocab["a"] = 999
                elif change == "bool":
                    vocab["<|end|>"] = False
                elif change == "missing_byte":
                    vocab["replacement"] = vocab.pop("a")
                else:
                    vocab["<|end|>"], vocab["a"] = vocab["a"], vocab["<|end|>"]
                with self.assertRaises(ValueError):
                    capsule.validate_tokenizer(vocab, self.merges, 259, 0)

    def test_tokenizer_refuses_invalid_merge_lineage(self):
        for merges in (
            "#version: 0.1\na b\nab c\n",
            "#version: 0.2\nab c\na b\n",  # Operand used before creation.
            "#version: 0.2\na b\na b\n",   # Duplicate product.
            "#version: 0.2\na b\na c\n",   # Product absent from vocabulary.
            "#version: 0.2\na b c\n",
            "#version: 0.2\na b\n",         # Orphaned vocabulary entry.
            "",
        ):
            with self.subTest(merges=merges), self.assertRaises(ValueError):
                capsule.validate_tokenizer(self.vocab, merges, 259, 0)

    def test_tokenizer_refuses_merge_rank_id_disagreement(self):
        self.vocab["ab"], self.vocab["abc"] = 258, 257
        with self.assertRaisesRegex(ValueError, "merge rank/ID"):
            capsule.validate_tokenizer(self.vocab, self.merges, 259, 0)

    def test_duplicate_json_keys_are_rejected(self):
        for text in ('{"a": 0, "a": 1}', '{"nested": {"seed": 0, "seed": 1}}'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                json.loads(text, object_pairs_hook=capsule.unique_object)

    def test_required_lineage_fields_cannot_be_omitted(self):
        fields = (
            ("source", "commit"), ("source", "files"), ("architecture", "config"),
            ("architecture", "type"), ("architecture", "features"),
            ("tokenizer", "training_revision"), ("tokenizer", "library_version"),
            ("tokenizer", "min_frequency"),
            ("data", "license"), ("data", "revision"), ("data", "split"),
            ("data", "reported_reference"),
            ("licenses", "code"), ("licenses", "checkpoint"),
            ("checkpoint", "training_seed"), ("checkpoint", "sha256"),
            ("replay", "seed"), ("replay", "dependency_lock"), ("replay", "contract"),
        )
        for section, field in fields:
            with self.subTest(section=section, field=field):
                manifest = copy.deepcopy(self.manifest)
                del manifest[section][field]
                with self.assertRaisesRegex(ValueError, "lineage field"):
                    capsule.validate_manifest(manifest)

    def test_source_map_refuses_omission_path_escape_and_changed_digest(self):
        for change in ("omit", "escape", "digest", "revision"):
            with self.subTest(change=change):
                manifest = copy.deepcopy(self.manifest)
                if change == "omit":
                    manifest["source"]["files"].pop()
                elif change == "escape":
                    manifest["source"]["files"][0]["destination"] = "../model.py"
                elif change == "digest":
                    manifest["source"]["files"][0]["destination_sha256"] = "0" * 64
                else:
                    manifest["source"]["commit"] = "0" * 40
                with self.assertRaises(ValueError):
                    capsule.validate_manifest(manifest)

    def test_source_byte_drift_is_rejected_without_writing(self):
        read_bytes = Path.read_bytes

        def drift(path):
            original = read_bytes(path)
            return original + b"\n" if path == ROOT / "model.py" else original

        with patch.object(Path, "read_bytes", drift):
            with self.assertRaisesRegex(ValueError, "source digest mismatch: model.py"):
                capsule.validate_manifest(self.manifest)

    def test_architecture_disagreement_is_rejected(self):
        for field in ("config", "unique_parameters"):
            with self.subTest(field=field):
                manifest = copy.deepcopy(self.manifest)
                if field == "config":
                    manifest["architecture"][field]["n_layer"] = 9
                else:
                    manifest["architecture"][field] += 1
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    capsule.validate_manifest(manifest)

    def test_invented_dataset_license_checkpoint_or_artifact_lineage_is_rejected(self):
        edits = (
            ("data", "revision", "unverified-revision"),
            ("checkpoint", "sha256", "0" * 64),
            ("checkpoint", "training_seed", 1337),
            ("checkpoint", "rng_state", "PRESENT"),
        )
        for section, field, value in edits:
            with self.subTest(section=section, field=field):
                manifest = copy.deepcopy(self.manifest)
                manifest[section][field] = value
                with self.assertRaises(ValueError):
                    capsule.validate_manifest(manifest)
        self.manifest["data"]["license"]["verified"] = "Apache-2.0"
        with self.assertRaisesRegex(ValueError, "license is unknown"):
            capsule.validate_manifest(self.manifest)
        self.manifest = capsule.load_json(ROOT / "tokenizer/capsule.json")
        for field in ("status", "sha256"):
            with self.subTest(artifact_field=field):
                manifest = copy.deepcopy(self.manifest)
                manifest["artifacts"]["checkpoints/latest.pt"][field] = "VERIFIED"
                with self.assertRaisesRegex(ValueError, "no verified lineage"):
                    capsule.validate_manifest(manifest)

    def test_missing_artifact_entry_is_rejected(self):
        del self.manifest["artifacts"]["data/train.bin"]
        with self.assertRaisesRegex(ValueError, "incomplete artifact"):
            capsule.validate_manifest(self.manifest)

    def test_license_evidence_cannot_be_omitted(self):
        for license_name in ("code", "tokenizer", "checkpoint"):
            with self.subTest(license_name=license_name):
                manifest = copy.deepcopy(self.manifest)
                del manifest["licenses"][license_name]["evidence"]
                with self.assertRaisesRegex(ValueError, "lineage field"):
                    capsule.validate_manifest(manifest)

    def test_file_presence_never_upgrades_unknown_lineage(self):
        with patch.object(Path, "exists", return_value=True):
            report = capsule.validate_manifest(self.manifest)
        self.assertEqual(report["replay"], "BLOCKED")
        for artifact in report["artifacts"].values():
            self.assertEqual(artifact, {"status": "UNKNOWN", "presence": "PRESENT_UNVERIFIED"})

    def test_replay_metadata_cannot_claim_ready_or_a_historical_seed(self):
        for field, value in (("status", "READY"), ("implementation", "IMPLEMENTED"),
                             ("seed", True), ("seed", 42), ("historical_seed", 1337),
                             ("dependency_lock", "available"), ("blockers", [])):
            with self.subTest(field=field):
                manifest = copy.deepcopy(self.manifest)
                manifest["replay"][field] = value
                with self.assertRaises(ValueError):
                    capsule.validate_manifest(manifest)

    def test_cli_distinguishes_source_validity_from_replay_readiness(self):
        for argv, expected in (([], 0), (["--require-replay"], 2)):
            with self.subTest(argv=argv), contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(capsule.main(argv), expected)
                report = json.loads(stdout.getvalue())
                self.assertTrue(report["valid"])
                self.assertEqual(report["replay"], "BLOCKED")

    def test_cli_refuses_missing_manifest(self):
        with patch.object(capsule, "load_json", side_effect=FileNotFoundError("missing capsule.json")):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(capsule.main([]), 1)
        self.assertFalse(json.loads(stdout.getvalue())["valid"])


if __name__ == "__main__":
    unittest.main()
