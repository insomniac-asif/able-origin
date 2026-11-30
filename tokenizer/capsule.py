"""Validate the source-only Origin capsule without importing the training stack."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import stat


ROOT = Path(__file__).resolve().parents[1]
# Anchors from the pinned Git blobs, independent of editable manifest claims.
# Tests compare both these anchors and the manifest to the Git object bytes.
SOURCE_SHA256 = {
    "model.py": "87cfd5f1b447b502637775e352259305b3ebd49c64f20ff448aa198196f2279f",
    "prepare_data.py": "265bb4d02bb2d58148740b24964325822754ed420460b6acc9146e876d65674e",
    "train.py": "b4cebe2ee226ff6f2abca48577100eef791365c32dba9f123a635801648a3b1b",
    "README.md": "cebceafcbb01c093453f848da0e371807f54f4b775b8ab09098ed6397eee8181",
    "tokenizer/vocab.json": "5cc82871c38ed4cbb432539cb033253e44a56dfe6d4144854ef686197b1139dd",
    "tokenizer/merges.txt": "66784beb1516ba63b77c502c8902c69cdc5683fda966f822bbd291c0be977c3d",
}
SOURCE_PATHS = tuple(SOURCE_SHA256)
ARTIFACT_PATHS = (
    "data/TinyStories-train.txt", "data/TinyStories-valid.txt",
    "data/train.bin", "data/val.bin", "checkpoints/latest.pt",
    "checkpoints/best.pt", "able-origin-fp16.pt",
)
UNKNOWN = "UNKNOWN"
VERIFICATION_SCOPE = {
    "source": "PINNED_BYTES_AND_STATIC_METADATA",
    "tokenizer": "VOCAB_AND_MERGE_STRUCTURE_ONLY",
    "external_artifacts": {"presence": "CHECKED", "contents": "NOT_CHECKED", "provenance": UNKNOWN},
    "historical_training": "UNVERIFIED",
    "numerical_replay": "NOT_RUN",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_fields(value, fields, context):
    """Every lineage object has a closed set of required fields."""
    require(isinstance(value, dict), f"invalid {context} lineage object")
    require(set(value) == set(fields), f"missing or unsupported {context} lineage fields")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def artifact_presence(root, relative):
    """Inspect below the trusted checkout root; never follow links/reparse points."""
    parts = Path(relative).parts
    path = root
    for index, part in enumerate(parts):
        path = path / part
        try:
            info = path.lstat()
        except FileNotFoundError:
            return "ABSENT"
        require(not stat.S_ISLNK(info.st_mode) and not (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ), f"artifact path contains a symlink or reparse point: {relative}")
        if index < len(parts) - 1:
            require(stat.S_ISDIR(info.st_mode), f"artifact parent must be a directory: {relative}")
        else:
            require(stat.S_ISREG(info.st_mode), f"artifact must be a regular file: {relative}")
    return "PRESENT_UNVERIFIED"


def byte_alphabet():
    """The 256 byte-to-Unicode symbols used by byte-level BPE."""
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    return {chr(b) for b in visible} | {chr(256 + i) for i in range(256 - len(visible))}


def validate_tokenizer(vocab, merge_text, expected_size, end_id):
    require(isinstance(vocab, dict), "vocabulary must be an object")
    require(len(vocab) == expected_size, "vocabulary size mismatch")
    require(all(type(i) is int for i in vocab.values()), "token IDs must be integers")
    require(set(vocab.values()) == set(range(expected_size)), "token IDs must be unique and contiguous")
    require(vocab.get("<|end|>") == end_id, "end token ID mismatch")
    known = byte_alphabet() | {"<|end|>"}
    require(known <= vocab.keys(), "missing byte alphabet or end token")
    lines = merge_text.splitlines()
    require(lines and lines[0] == "#version: 0.2", "unsupported merge header")
    for rank, line in enumerate(lines[1:]):
        pair = line.split()
        require(len(pair) == 2, f"invalid merge at rank {rank}")
        left, right = pair
        require(left in known and right in known, f"merge operand unavailable at rank {rank}")
        token = left + right
        require(token in vocab and token not in known, f"invalid merge product at rank {rank}")
        require(vocab[token] == len(known), f"merge rank/ID mismatch at rank {rank}")
        known.add(token)
    require(known == vocab.keys(), "vocabulary contains tokens without merge lineage")
    return len(lines) - 1


def validate_manifest(manifest, root=ROOT):
    """Check pinned code/tokenizer bytes and refuse invented artifact lineage."""
    try:
        require_fields(manifest, ("schema_version", "evidence_level", "verification_scope", "source",
                                 "architecture", "tokenizer", "data", "licenses", "checkpoint",
                                 "artifacts", "replay"), "capsule")
        require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
                "unsupported capsule schema")
        require(manifest["evidence_level"] == "SOURCE_ONLY", "unsupported evidence level")
        scope = manifest["verification_scope"]
        require_fields(scope, ("source", "tokenizer", "external_artifacts", "historical_training",
                               "numerical_replay"), "verification scope")
        require_fields(scope["external_artifacts"], ("presence", "contents", "provenance"),
                       "external artifact verification scope")
        require(manifest["verification_scope"] == VERIFICATION_SCOPE, "unexpected verification scope")
        source = manifest["source"]
        require_fields(source, ("repository", "commit", "files"), "source")
        require(source["repository"] == "https://github.com/insomniac-asif/able-origin", "unexpected source")
        require(source["commit"] == "d9b75bc5d7871717b8ced9309fe52fe79afdbd53", "unexpected source revision")
        entries = source["files"]
        require(isinstance(entries, list) and len(entries) == len(SOURCE_PATHS), "incomplete source map")
        for entry in entries:
            require_fields(entry, ("origin", "destination", "origin_sha256", "destination_sha256"),
                           "source map entry")
        require({e["destination"] for e in entries} == set(SOURCE_PATHS), "unexpected source map paths")
        for entry in entries:
            path = entry["destination"]
            require(entry["origin"] == path, "source map must preserve paths")
            require(entry["origin_sha256"] == entry["destination_sha256"] == SOURCE_SHA256[path],
                    f"pinned source digest mismatch: {path}")
            digest = hashlib.sha256((root / path).read_bytes()).hexdigest()
            require(entry["origin_sha256"] == entry["destination_sha256"] == digest,
                    f"source digest mismatch: {path}")

        architecture = manifest["architecture"]
        require_fields(architecture, ("type", "features", "config", "unique_parameters"), "architecture")
        require_fields(architecture["config"], ("vocab_size", "n_layer", "n_head", "d_model", "d_ff",
                                                "max_seq", "dropout", "rope_base"), "architecture config")
        require(architecture["type"] == "decoder-only causal transformer", "unexpected architecture type")
        require(architecture["features"] == ["RMSNorm pre-norm", "RoPE", "SwiGLU",
                "tied input/output embeddings", "bias-free linear layers"], "unexpected architecture features")
        tree = ast.parse((root / "model.py").read_text(encoding="utf-8"))
        config = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OriginConfig")
        defaults = {node.target.id: ast.literal_eval(node.value) for node in config.body
                    if isinstance(node, ast.AnnAssign)}
        # Exact types reject bools and integer/float equality coercions.
        require(all(type(architecture["config"][key]) is type(value) for key, value in defaults.items()),
                "architecture/config numeric type mismatch")
        require(architecture["config"] == defaults, "architecture/config mismatch")
        c = defaults
        count = c["vocab_size"] * c["d_model"] + c["n_layer"] * (
            4 * c["d_model"] ** 2 + 3 * c["d_model"] * c["d_ff"] + 2 * c["d_model"]
        ) + c["d_model"]
        require(type(architecture["unique_parameters"]) is int and architecture["unique_parameters"] == count,
                "parameter count mismatch")

        tokenizer = manifest["tokenizer"]
        require_fields(tokenizer, ("algorithm", "vocab_size", "merge_count", "end_token_id",
                                   "training_source", "training_revision", "library_version",
                                   "min_frequency"), "tokenizer")
        require(all(type(tokenizer[key]) is int for key in
                    ("vocab_size", "merge_count", "end_token_id", "min_frequency")),
                "tokenizer numeric fields must be integers, not booleans or floats")
        require(tokenizer["algorithm"] == "ByteLevelBPETokenizer", "unexpected tokenizer algorithm")
        require(tokenizer["training_source"] == "data/TinyStories-train.txt", "unexpected tokenizer training split")
        require(tokenizer["training_revision"] == tokenizer["library_version"] == UNKNOWN,
                "tokenizer training provenance is unknown")
        require(tokenizer["vocab_size"] == c["vocab_size"], "model/tokenizer vocabulary mismatch")
        require(type(tokenizer["end_token_id"]) is int and tokenizer["end_token_id"] == 0,
                "unexpected end token ID")
        require(tokenizer["min_frequency"] == 2, "unexpected tokenizer minimum frequency")
        vocab = load_json(root / "tokenizer/vocab.json")
        merges = validate_tokenizer(vocab,
                                    (root / "tokenizer/merges.txt").read_text(encoding="utf-8"),
                                    tokenizer["vocab_size"], tokenizer["end_token_id"])
        require(merges == tokenizer["merge_count"], "merge count mismatch")

        data = manifest["data"]
        require_fields(data, ("name", "reported_reference", "revision", "license", "split", "encoding"),
                       "data")
        require_fields(data["license"], ("verified", "evidence"), "dataset license")
        require_fields(data["split"], ("train", "validation", "method", "overlap_checked"), "data split")
        require_fields(data["encoding"], ("dtype", "story_delimiter", "appended_token"), "data encoding")
        require(data["name"] == "TinyStories", "unexpected dataset")
        require(data["reported_reference"] == "https://arxiv.org/abs/2305.07759", "missing dataset reference")
        require(data["revision"] == data["license"]["verified"] == UNKNOWN, "dataset revision/license is unknown")
        require(isinstance(data["license"]["evidence"], str) and bool(data["license"]["evidence"].strip()),
                "missing or invalid dataset license evidence")
        require(data["split"]["train"] == ARTIFACT_PATHS[0] and
                data["split"]["validation"] == ARTIFACT_PATHS[1], "unexpected split paths")
        require(data["split"]["method"] == "predefined files; no resplit in code", "unexpected split method")
        require(data["split"]["overlap_checked"] == UNKNOWN, "split overlap is unknown")
        require(data["encoding"]["dtype"] == "uint16-native-endian" and
                data["encoding"]["story_delimiter"] == "<|endoftext|>" and
                data["encoding"]["appended_token"] == "<|end|>", "unexpected data encoding")

        licenses = manifest["licenses"]
        require_fields(licenses, ("code", "tokenizer", "checkpoint"), "licenses")
        require_fields(licenses["code"], ("reported", "verified", "evidence"), "code license")
        require_fields(licenses["tokenizer"], ("verified", "evidence"), "tokenizer license")
        require_fields(licenses["checkpoint"], ("verified", "evidence"), "checkpoint license")
        require(licenses["code"]["reported"] == "Apache-2.0", "missing reported code license")
        require(licenses["code"]["verified"] == licenses["tokenizer"]["verified"] ==
                licenses["checkpoint"]["verified"] == UNKNOWN, "artifact licenses are unverified")
        for license_info in licenses.values():
            require(isinstance(license_info["evidence"], str) and bool(license_info["evidence"].strip()),
                    "missing license evidence")
        checkpoint = manifest["checkpoint"]
        require_fields(checkpoint, ("reported_initialization", "reported_release", "sha256", "training_seed",
                                    "environment", "dataset_revision", "rng_state"), "checkpoint")
        require(checkpoint["reported_initialization"] == "random", "missing initialization lineage")
        for key in ("sha256", "training_seed", "environment", "dataset_revision", "rng_state"):
            require(checkpoint[key] == UNKNOWN, f"checkpoint {key} is unknown")
        require(checkpoint["reported_release"] ==
                "https://github.com/insomniac-asif/able-origin/releases/tag/v1.0", "missing release reference")

        artifacts = manifest["artifacts"]
        require_fields(artifacts, ARTIFACT_PATHS, "artifact")
        presence = {}
        for path, artifact in artifacts.items():
            require_fields(artifact, ("status", "sha256"), "artifact")
            require(artifact["status"] == artifact["sha256"] == UNKNOWN,
                    f"artifact has no verified lineage: {path}")
            # Presence is not provenance. Never open, load, or deserialize these files.
            presence[path] = artifact_presence(root, path)

        replay = manifest["replay"]
        require_fields(replay, ("status", "seed", "historical_seed", "dependency_lock", "implementation",
                                "contract", "blockers"), "replay")
        require(type(replay["seed"]) is int and replay["seed"] == 1337, "unexpected prospective seed")
        require(replay["status"] == "BLOCKED" and replay["implementation"] == "NOT_IMPLEMENTED",
                "training replay is not implemented or ready")
        require(replay["historical_seed"] == replay["dependency_lock"] == UNKNOWN,
                "historical replay provenance is unknown")
        require(replay["contract"] == "REPRODUCIBILITY.md#fixed-seed-replay-contract", "missing replay contract")
        require(isinstance(replay["blockers"], list) and bool(replay["blockers"]) and
                all(isinstance(blocker, str) and bool(blocker.strip()) for blocker in replay["blockers"]),
                "missing or invalid replay blockers")
        return {"evidence_level": "SOURCE_ONLY", "source_files": len(entries),
                "verification_scope": manifest["verification_scope"],
                "vocab_size": len(vocab), "merges": merges,
                "artifacts": {p: {"status": UNKNOWN, "presence": state} for p, state in presence.items()},
                "replay": "BLOCKED"}
    except (KeyError, TypeError, AttributeError, StopIteration) as exc:
        raise ValueError(f"missing or invalid lineage field: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-replay", action="store_true", help="exit 2 while replay is blocked")
    args = parser.parse_args(argv)
    try:
        report = validate_manifest(load_json(ROOT / "tokenizer/capsule.json"))
    except (ValueError, OSError, SyntaxError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}))
        return 1
    print(json.dumps({"valid": True, **report}, indent=2, sort_keys=True))
    return 2 if args.require_replay else 0


if __name__ == "__main__":
    raise SystemExit(main())
