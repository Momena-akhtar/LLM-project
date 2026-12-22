"""Tests for custom tokenizer export and ID preservation. Author: Momena Akhtar."""

import json
import sys
from pathlib import Path

import pytest

from urdu_llm.data.tokenizer import EOT, export_tokenizer


def test_export_preserves_merge_and_end_of_text_ids(tmp_path):
    source = tmp_path / "source.json"
    output = tmp_path / "exported"
    source.write_text(
        json.dumps(
            {
                "format": "urdu-bpe-1",
                "vocab_size": 261,
                "special_tokens": {EOT: 256},
                "num_merges": 4,
                "pretokenize_pattern": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[\p{L}\p{M}\u200c\u200d]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}\u200c\u200d]+|\s+(?!\S)|\s+",
                "merges": [[104, 101], [257, 108], [258, 108], [259, 111]],
            }
        ),
        encoding="utf-8",
    )

    tokenizer = export_tokenizer(source, output)

    assert tokenizer.encode("hello", add_special_tokens=False) == [260]
    assert tokenizer.encode(EOT, add_special_tokens=False) == [256]
    assert tokenizer.decode([260], skip_special_tokens=False) == "hello"
    assert tokenizer.eos_token_id == tokenizer.pad_token_id == 256
    assert (output / "tokenizer.json").exists()


def test_export_matches_assignment_1_tokenizer_when_available(tmp_path):
    assignment = Path(__file__).resolve().parents[1].parent / "Assignment01" / "bpe-urdu-tokenizer"
    source = assignment / "data" / "tokenizer" / "tokenizer.json"
    if not source.is_file():
        pytest.skip("Assignment 1 tokenizer checkout is not present beside this repository")
    sys.path.insert(0, str(assignment / "src"))
    from urdu_bpe.bpe import BPETokenizer

    reference = BPETokenizer.load(source)
    tokenizer = export_tokenizer(source, tmp_path / "exported")
    samples = [
        "یہ ایک اردو جملہ ہے۔",
        "English and اردو mixed text 123.",
        "أُردُو، diacritics: shaddaّ",
        "emoji 🙂 and\nwhitespace\tcheck",
        EOT,
        " leading and trailing ",
    ]

    for text in samples:
        expected = reference.encode(text)
        actual = tokenizer.encode(text, add_special_tokens=False)
        assert actual == expected
        assert tokenizer.decode(actual, skip_special_tokens=False) == text
