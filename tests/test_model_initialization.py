"""Tests for Qwen embedding initialization. Author: Momena Akhtar."""

import pytest

from urdu_llm.cpt.initialize_model import _source_byte_ids
from urdu_llm.data.tokenizer import _bytes_to_unicode


class FakeTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab

    def get_vocab(self):
        return self.vocab


def test_source_byte_ids_maps_all_byte_values():
    symbols = _bytes_to_unicode()
    vocab = {symbol: byte + 10 for byte, symbol in symbols.items()}

    assert _source_byte_ids(FakeTokenizer(vocab)) == list(range(10, 266))


def test_source_byte_ids_rejects_missing_byte_symbols():
    symbols = _bytes_to_unicode()
    vocab = {symbols[byte]: byte for byte in range(255)}

    with pytest.raises(ValueError, match="1 missing"):
        _source_byte_ids(FakeTokenizer(vocab))
