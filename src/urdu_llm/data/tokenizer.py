"""Export the custom BPE tokenizer to Hugging Face format. Author: Momena Akhtar."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

EOT = "<|endoftext|>"


def _bytes_to_unicode() -> dict[int, str]:
    """Map all 256 byte values to distinct printable Unicode symbols."""
    visible = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = visible.copy()
    extra = 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    return {byte: chr(codepoint) for byte, codepoint in zip(visible, codepoints, strict=True)}


def load_custom_vocab_bytes(path: Path) -> list[bytes]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != "urdu-bpe-1":
        raise ValueError(f"{path}: expected an urdu-bpe-1 tokenizer")
    if data.get("special_tokens") != {EOT: 256}:
        raise ValueError(f"{path}: expected {EOT!r} to have id 256")
    if data.get("num_merges") != len(data.get("merges", [])):
        raise ValueError(f"{path}: merge count does not match tokenizer metadata")

    raw_vocab = [bytes([byte]) for byte in range(256)] + [EOT.encode("ascii")]
    for merge in data["merges"]:
        if len(merge) != 2:
            raise ValueError(f"{path}: invalid merge {merge!r}")
        left, right = merge
        if not (0 <= left < len(raw_vocab) and 0 <= right < len(raw_vocab)):
            raise ValueError(f"{path}: merge {merge!r} references an unknown token")
        if 256 in (left, right):
            raise ValueError(f"{path}: special token id 256 must not participate in merges")
        raw_vocab.append(raw_vocab[left] + raw_vocab[right])

    if len(raw_vocab) != data.get("vocab_size"):
        raise ValueError(
            f"{path}: reconstructed vocabulary has {len(raw_vocab)} entries; "
            f"header says {data.get('vocab_size')}"
        )
    return raw_vocab


def _load_merges(path: Path) -> tuple[dict[str, int], list[tuple[str, str]], str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_vocab = load_custom_vocab_bytes(path)
    raw_merges = data["merges"]

    byte_symbols = _bytes_to_unicode()
    byte_translation = str.maketrans({chr(byte): symbol for byte, symbol in byte_symbols.items()})
    visible_vocab = [
        EOT if token_id == 256 else token.decode("latin-1").translate(byte_translation)
        for token_id, token in enumerate(raw_vocab)
    ]
    vocab = {token: token_id for token_id, token in enumerate(visible_vocab)}
    merges = [(visible_vocab[left], visible_vocab[right]) for left, right in raw_merges]
    return vocab, merges, data["pretokenize_pattern"]


def export_tokenizer(source: Path, output_dir: Path) -> PreTrainedTokenizerFast:
    """Build and save a fast tokenizer while preserving every Assignment 1 token ID."""
    vocab, merges, pattern = _load_merges(source)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens([AddedToken(EOT, normalized=False, special=True)])
    if backend.token_to_id(EOT) != 256:
        raise RuntimeError("Hugging Face tokenizer did not preserve the end-of-document token ID")

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=EOT,
        pad_token=EOT,
        clean_up_tokenization_spaces=False,
    )
    if tokenizer.eos_token_id != 256 or tokenizer.pad_token_id != 256:
        raise RuntimeError("Hugging Face tokenizer has inconsistent EOS/padding IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    metadata = {
        "source_tokenizer": str(source),
        "source_format": "urdu-bpe-1",
        "base_vocab_size": len(vocab),
        "eos_token": EOT,
        "eos_token_id": 256,
        "pretokenize_pattern": pattern,
    }
    (output_dir / "urdu_bpe_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return tokenizer


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Export the Assignment 1 byte-level BPE tokenizer for Hugging Face."
    )
    parser.add_argument("--source", type=Path, required=True, help="Assignment 1 tokenizer.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export_tokenizer(args.source, args.output_dir)


if __name__ == "__main__":
    main()
