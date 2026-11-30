"""Offline source/metadata controls; no model, corpus, or checkpoint execution."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("origin_capsule", ROOT / "tokenizer/capsule.py")
capsule = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capsule)


def object_paths(value, path=()):
    """Visit every manifest object, including records inside arrays."""
    if isinstance(value, dict):
        yield path
        for key, child in value.items():
            yield from object_paths(child, path + (key,))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from object_paths(child, path + (index,))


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
        with patch.object(Path, "lstat", side_effect=FileNotFoundError):
            report = capsule.validate_manifest(self.manifest)
        self.assertEqual(report["source_files"], 6)
        self.assertEqual((report["vocab_size"], report["merges"]), (8192, 7935))
        self.assertEqual(report["replay"], "BLOCKED")
        self.assertEqual(len(report["artifacts"]), 7)
        for artifact in report["artifacts"].values():
            self.assertEqual(artifact, {"status": "UNKNOWN", "presence": "ABSENT"})
        self.assertEqual(report["verification_scope"]["external_artifacts"],
                         {"presence": "CHECKED", "contents": "NOT_CHECKED", "provenance": "UNKNOWN"})
        self.assertEqual(report["verification_scope"]["historical_training"], "UNVERIFIED")
        self.assertEqual(report["verification_scope"]["numerical_replay"], "NOT_RUN")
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

    def test_every_manifest_object_refuses_unknown_verification_and_acceptance_fields(self):
        for path in object_paths(self.manifest):
            for field in ("content_verified", "owner_accepted"):
                with self.subTest(path=path, field=field):
                    manifest = copy.deepcopy(self.manifest)
                    target = manifest
                    for part in path:
                        target = target[part]
                    target[field] = True
                    with self.assertRaises(ValueError):
                        capsule.validate_manifest(manifest)

    def test_free_text_lineage_cannot_contain_nested_claim_objects(self):
        for path, value in (
            (("data", "license", "evidence"), {"content_verified": True}),
            (("replay", "blockers"), {"owner_accepted": True}),
            (("replay", "blockers"), [{"owner_accepted": True}]),
        ):
            with self.subTest(path=path, value=value):
                manifest = copy.deepcopy(self.manifest)
                target = manifest
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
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

    def test_coordinated_source_and_manifest_drift_is_rejected(self):
        read_bytes = Path.read_bytes
        changed = read_bytes(ROOT / "model.py") + b"\n"
        digest = hashlib.sha256(changed).hexdigest()
        entry = next(e for e in self.manifest["source"]["files"] if e["origin"] == "model.py")
        entry["origin_sha256"] = entry["destination_sha256"] = digest

        def drift(path):
            return changed if path == ROOT / "model.py" else read_bytes(path)

        with patch.object(Path, "read_bytes", drift):
            with self.assertRaisesRegex(ValueError, "pinned source digest mismatch: model.py"):
                capsule.validate_manifest(self.manifest)

    def test_source_map_and_checkout_match_independent_pinned_git_blobs(self):
        # Read Git object bytes directly, without the capsule's hash/validation helpers.
        revision = "d9b75bc5d7871717b8ced9309fe52fe79afdbd53"
        self.assertEqual(self.manifest["source"]["commit"], revision)
        for entry in self.manifest["source"]["files"]:
            with self.subTest(path=entry["origin"]):
                result = subprocess.run(
                    ["git", "--no-lazy-fetch", "--no-replace-objects", "-C", str(ROOT), "cat-file", "blob",
                     revision + ":" + entry["origin"]], capture_output=True, check=False,
                )
                self.assertEqual(result.returncode, 0, "pinned Git blob unavailable; cannot verify source")
                digest = hashlib.sha256(result.stdout).hexdigest()
                self.assertEqual(capsule.SOURCE_SHA256[entry["destination"]], digest)
                self.assertEqual(entry["origin_sha256"], digest)
                self.assertEqual(entry["destination_sha256"], digest)
                self.assertEqual((ROOT / entry["destination"]).read_bytes(), result.stdout)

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

    def test_numeric_metadata_requires_exact_json_types_and_cli_exit_one(self):
        paths = [("schema_version",), ("architecture", "unique_parameters"), ("replay", "seed")]
        paths += [("architecture", "config", key) for key in self.manifest["architecture"]["config"]]
        paths += [("tokenizer", key) for key in ("vocab_size", "merge_count", "end_token_id", "min_frequency")]
        load_json = capsule.load_json
        for path in paths:
            original = self.manifest
            for part in path:
                original = original[part]
            wrong_number = float(original) if type(original) is int else int(original)
            for value in (True, False, str(original), None, wrong_number):
                with self.subTest(path=path, value=value):
                    manifest = copy.deepcopy(self.manifest)
                    target = manifest
                    for part in path[:-1]:
                        target = target[part]
                    target[path[-1]] = value
                    with self.assertRaises(ValueError):
                        capsule.validate_manifest(manifest)

                    def mutated_json(json_path):
                        return manifest if json_path == ROOT / "tokenizer/capsule.json" else load_json(json_path)

                    with patch.object(capsule, "load_json", mutated_json):
                        with contextlib.redirect_stdout(io.StringIO()) as stdout:
                            self.assertEqual(capsule.main([]), 1)
                    self.assertFalse(json.loads(stdout.getvalue())["valid"])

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
        with self.assertRaisesRegex(ValueError, "incomplete artifact lineage|artifact lineage fields"):
            capsule.validate_manifest(self.manifest)

    def test_artifact_records_cannot_smuggle_verification_claims(self):
        for path in capsule.ARTIFACT_PATHS:
            with self.subTest(path=path):
                manifest = copy.deepcopy(self.manifest)
                manifest["artifacts"][path]["content_verified"] = True
                manifest["artifacts"][path]["provenance"] = "VERIFIED"
                with self.assertRaisesRegex(ValueError, "unsupported artifact lineage fields"):
                    capsule.validate_manifest(manifest)

    def test_license_evidence_cannot_be_omitted(self):
        for license_name in ("code", "tokenizer", "checkpoint"):
            with self.subTest(license_name=license_name):
                manifest = copy.deepcopy(self.manifest)
                del manifest["licenses"][license_name]["evidence"]
                with self.assertRaisesRegex(ValueError, "lineage field"):
                    capsule.validate_manifest(manifest)

    def test_verification_scope_is_required_and_cannot_claim_more_evidence(self):
        del self.manifest["verification_scope"]
        with self.assertRaisesRegex(ValueError, "lineage field"):
            capsule.validate_manifest(self.manifest)
        self.manifest = capsule.load_json(ROOT / "tokenizer/capsule.json")
        for field in self.manifest["verification_scope"]:
            for change in ("omit", "upgrade"):
                with self.subTest(field=field, change=change):
                    manifest = copy.deepcopy(self.manifest)
                    if change == "omit":
                        del manifest["verification_scope"][field]
                    else:
                        manifest["verification_scope"][field] = "VERIFIED"
                    with self.assertRaisesRegex(ValueError, "verification scope"):
                        capsule.validate_manifest(manifest)
        for field in ("contents", "provenance"):
            with self.subTest(external_artifacts=field):
                manifest = copy.deepcopy(self.manifest)
                manifest["verification_scope"]["external_artifacts"][field] = "VERIFIED"
                with self.assertRaisesRegex(ValueError, "verification scope"):
                    capsule.validate_manifest(manifest)

    def test_file_presence_never_upgrades_unknown_lineage(self):
        open_file = Path.open

        def regular_artifacts(path):
            mode = stat.S_IFREG if path.relative_to(ROOT).as_posix() in capsule.ARTIFACT_PATHS else stat.S_IFDIR
            return SimpleNamespace(st_mode=mode, st_file_attributes=0)

        def source_only_open(path, *args, **kwargs):
            self.assertIn(path.relative_to(ROOT).as_posix(), capsule.SOURCE_PATHS,
                          "capsule must not open external artifacts")
            return open_file(path, *args, **kwargs)

        with patch.object(Path, "lstat", regular_artifacts), patch.object(Path, "open", source_only_open):
            report = capsule.validate_manifest(self.manifest)
        self.assertEqual(report["replay"], "BLOCKED")
        for artifact in report["artifacts"].values():
            self.assertEqual(artifact, {"status": "UNKNOWN", "presence": "PRESENT_UNVERIFIED"})

    def test_artifact_presence_refuses_nonfiles_and_links_with_cli_exit_one(self):
        leaf = capsule.ARTIFACT_PATHS[0]
        cases = [(leaf, mode, 0) for mode in (stat.S_IFDIR, stat.S_IFIFO, stat.S_IFSOCK,
                                             stat.S_IFCHR, stat.S_IFBLK, stat.S_IFLNK)]
        cases += [(leaf, stat.S_IFREG, 0x400), ("data", stat.S_IFLNK, 0),
                  ("data", stat.S_IFDIR, 0x400), ("data", stat.S_IFREG, 0)]
        for target, mode, attributes in cases:
            with self.subTest(target=target, mode=mode, attributes=attributes):
                def nonfile_artifact(path):
                    if path == ROOT / target:
                        return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
                    if path == ROOT / "data":
                        return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0)
                    raise FileNotFoundError(path)

                with patch.object(Path, "lstat", nonfile_artifact):
                    with self.assertRaisesRegex(ValueError, "artifact"):
                        capsule.validate_manifest(self.manifest)
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        self.assertEqual(capsule.main([]), 1)
                self.assertFalse(json.loads(stdout.getvalue())["valid"])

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
