import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = ROOT / "tokenizer" / "vocab.json"
MERGES_PATH = ROOT / "tokenizer" / "merges.txt"

VOCAB_SIZE = 8192
BYTE_ALPHABET_SIZE = 256
SPECIAL_TOKENS = {"<|end|>": 0}
MERGES_HEADER = "#version: 0.2"


def validate_tokenizer_artifacts(vocab_path, merges_path):
    with vocab_path.open(encoding="utf-8") as vocab_file:
        vocab = json.load(vocab_file)

    if not isinstance(vocab, dict):
        raise ValueError("vocabulary must be a JSON object")

    for token, expected_id in SPECIAL_TOKENS.items():
        if token not in vocab:
            raise ValueError(f"missing documented special token: {token}")
        if vocab[token] != expected_id:
            raise ValueError(
                f"documented special token {token} must have ID {expected_id}"
            )

    if len(vocab) != VOCAB_SIZE:
        raise ValueError(
            f"vocabulary must contain {VOCAB_SIZE} tokens, found {len(vocab)}"
        )

    non_integer_tokens = [
        token for token, token_id in vocab.items() if type(token_id) is not int
    ]
    if non_integer_tokens:
        raise ValueError("all vocabulary IDs must be integers")

    ids = list(vocab.values())
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate vocabulary IDs are not allowed")

    expected_ids = set(range(VOCAB_SIZE))
    actual_ids = set(ids)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        unexpected = sorted(actual_ids - expected_ids)
        raise ValueError(
            "vocabulary IDs must cover the documented 0..8191 boundary; "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    merge_lines = merges_path.read_text(encoding="utf-8").splitlines()
    if not merge_lines or merge_lines[0] != MERGES_HEADER:
        raise ValueError(f"merges file must start with {MERGES_HEADER!r}")

    first_merge_id = len(SPECIAL_TOKENS) + BYTE_ALPHABET_SIZE
    expected_merge_count = VOCAB_SIZE - first_merge_id
    entries = merge_lines[1:]
    if len(entries) != expected_merge_count:
        raise ValueError(
            f"merges file must contain {expected_merge_count} entries, "
            f"found {len(entries)}"
        )

    for rank, line in enumerate(entries):
        line_number = rank + 2
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(
                f"merge line {line_number} must contain exactly two tokens"
            )

        left, right = parts
        for token in (left, right):
            if token not in vocab:
                raise ValueError(
                    f"merge line {line_number} references missing token: {token}"
                )

        merged = left + right
        if merged not in vocab:
            raise ValueError(
                f"merge line {line_number} produces missing token: {merged}"
            )

        expected_output_id = first_merge_id + rank
        actual_output_id = vocab[merged]
        if actual_output_id != expected_output_id:
            raise ValueError(
                f"merge line {line_number} output {merged!r} must have ID "
                f"{expected_output_id}, found {actual_output_id}"
            )

        for token in (left, right):
            if vocab[token] >= actual_output_id:
                raise ValueError(
                    f"merge line {line_number} references token {token!r} "
                    "before that token is available"
                )

    return {
        "vocab_size": len(vocab),
        "merge_count": len(entries),
        "first_merge_id": first_merge_id,
        "last_merge_id": VOCAB_SIZE - 1,
    }


class TokenizerArtifactTests(unittest.TestCase):
    def setUp(self):
        self.vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        self.merge_lines = MERGES_PATH.read_text(encoding="utf-8").splitlines()

    def write_fixture(self, directory, vocab=None, merge_lines=None):
        directory = Path(directory)
        fixture_vocab = directory / "vocab.json"
        fixture_merges = directory / "merges.txt"
        fixture_vocab.write_text(
            json.dumps(self.vocab if vocab is None else vocab, ensure_ascii=False),
            encoding="utf-8",
        )
        fixture_merges.write_text(
            "\n".join(self.merge_lines if merge_lines is None else merge_lines)
            + "\n",
            encoding="utf-8",
        )
        return fixture_vocab, fixture_merges

    def test_committed_artifacts_are_consistent(self):
        result = validate_tokenizer_artifacts(VOCAB_PATH, MERGES_PATH)

        self.assertEqual(
            result,
            {
                "vocab_size": 8192,
                "merge_count": 7935,
                "first_merge_id": 257,
                "last_merge_id": 8191,
            },
        )

    def test_duplicate_vocab_id_is_rejected(self):
        vocab = self.vocab.copy()
        tokens_by_id = {token_id: token for token, token_id in vocab.items()}
        vocab[tokens_by_id[2]] = 1

        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_fixture(directory, vocab=vocab)
            with self.assertRaisesRegex(ValueError, "duplicate vocabulary IDs"):
                validate_tokenizer_artifacts(*paths)

    def test_invalid_merge_reference_is_rejected(self):
        merge_lines = self.merge_lines.copy()
        merge_lines[1] = "<missing-merge-reference> e"

        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_fixture(directory, merge_lines=merge_lines)
            with self.assertRaisesRegex(ValueError, "references missing token"):
                validate_tokenizer_artifacts(*paths)

    def test_missing_documented_special_token_is_rejected(self):
        vocab = self.vocab.copy()
        del vocab["<|end|>"]

        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_fixture(directory, vocab=vocab)
            with self.assertRaisesRegex(
                ValueError, "missing documented special token: <\\|end\\|>"
            ):
                validate_tokenizer_artifacts(*paths)


if __name__ == "__main__":
    unittest.main()
