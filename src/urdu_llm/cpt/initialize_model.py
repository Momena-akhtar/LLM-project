"""Initialize Qwen embeddings for the custom Urdu BPE vocabulary. Author: Momena Akhtar."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from urdu_llm.data.tokenizer import (
    EOT,
    _bytes_to_unicode,
    export_tokenizer,
    load_custom_vocab_bytes,
)


def _source_byte_ids(tokenizer: Any) -> list[int]:
    vocab = tokenizer.get_vocab()
    byte_symbols = _bytes_to_unicode()
    missing = [byte_symbols[byte] for byte in range(256) if byte_symbols[byte] not in vocab]
    if missing:
        sample = ", ".join(repr(symbol) for symbol in missing[:8])
        raise ValueError(
            "Source tokenizer is missing byte-level vocabulary entries "
            f"({len(missing)} missing; examples: {sample}); cannot safely initialize "
            "incomplete UTF-8 token embeddings."
        )
    return [vocab[byte_symbols[byte]] for byte in range(256)]


def _mean_rows(weight, ids: list[int]):
    import torch

    if not ids:
        raise ValueError("Cannot initialize an embedding from an empty token sequence")
    indices = torch.tensor(ids, device=weight.device, dtype=torch.long)
    return weight.index_select(0, indices).mean(dim=0)


def _initialize_embedding_rows(
    custom_vocab: list[bytes],
    source_tokenizer: Any,
    source_input_weight,
    source_output_weight,
):
    import torch

    byte_ids = _source_byte_ids(source_tokenizer)
    input_rows = torch.empty(
        (len(custom_vocab), source_input_weight.shape[1]),
        dtype=source_input_weight.dtype,
        device=source_input_weight.device,
    )
    output_rows = torch.empty(
        (len(custom_vocab), source_output_weight.shape[1]),
        dtype=source_output_weight.dtype,
        device=source_output_weight.device,
    )

    eot_id = source_tokenizer.eos_token_id
    if eot_id is None:
        raise ValueError("Source model tokenizer does not define an EOS token")

    valid_texts: list[str] = []
    valid_row_ids: list[int] = []
    byte_fallbacks: list[tuple[int, bytes]] = []
    for row_id, token_bytes in enumerate(custom_vocab):
        if row_id == 256:
            input_rows[row_id] = source_input_weight[eot_id]
            output_rows[row_id] = source_output_weight[eot_id]
            continue
        try:
            text = token_bytes.decode("utf-8")
        except UnicodeDecodeError:
            byte_fallbacks.append((row_id, token_bytes))
        else:
            valid_texts.append(text)
            valid_row_ids.append(row_id)

    batch_size = 256
    for start in range(0, len(valid_texts), batch_size):
        text_batch = valid_texts[start : start + batch_size]
        encoded = source_tokenizer(text_batch, add_special_tokens=False)["input_ids"]
        row_ids = valid_row_ids[start : start + batch_size]
        for row_id, source_ids in zip(row_ids, encoded, strict=True):
            if not source_ids:
                byte_fallbacks.append((row_id, custom_vocab[row_id]))
                continue
            input_rows[row_id] = _mean_rows(source_input_weight, source_ids)
            output_rows[row_id] = _mean_rows(source_output_weight, source_ids)

    for row_id, token_bytes in byte_fallbacks:
        ids = [byte_ids[byte] for byte in token_bytes]
        input_rows[row_id] = _mean_rows(source_input_weight, ids)
        output_rows[row_id] = _mean_rows(source_output_weight, ids)

    return input_rows, output_rows, len(byte_fallbacks)


def initialize_model(
    model_id: str,
    source_tokenizer_path: Path,
    output_dir: Path,
    *,
    revision: str | None = None,
) -> dict[str, Any]:
    """Save a Qwen checkpoint with the custom tokenizer and remapped embeddings."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    custom_vocab = load_custom_vocab_bytes(source_tokenizer_path)
    custom_tokenizer = export_tokenizer(source_tokenizer_path, output_dir)
    source_tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        use_fast=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.float32,
    )
    source_input = model.get_input_embeddings().weight.detach()
    source_output_layer = model.get_output_embeddings()
    if source_output_layer is None:
        raise ValueError("Source causal language model has no output embedding layer")
    source_output = source_output_layer.weight.detach()

    input_rows, output_rows, fallback_count = _initialize_embedding_rows(
        custom_vocab,
        source_tokenizer,
        source_input,
        source_output,
    )
    model.set_input_embeddings(torch.nn.Embedding.from_pretrained(input_rows, freeze=False))

    output_layer = torch.nn.Linear(
        source_output.shape[1],
        len(custom_vocab),
        bias=source_output_layer.bias is not None,
        device=source_output.device,
        dtype=source_output.dtype,
    )
    output_layer.weight.data.copy_(output_rows)
    if source_output_layer.bias is not None:
        output_layer.bias.data.zero_()
    model.set_output_embeddings(output_layer)

    model.config.vocab_size = len(custom_vocab)
    model.config.eos_token_id = 256
    model.config.pad_token_id = 256
    model.generation_config.eos_token_id = 256
    model.generation_config.pad_token_id = 256
    if model.config.tie_word_embeddings:
        model.tie_weights()

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    custom_tokenizer.save_pretrained(output_dir)
    tokenizer_hash = hashlib.sha256(source_tokenizer_path.read_bytes()).hexdigest()
    report = {
        "source_model": model_id,
        "source_model_revision": model.config._commit_hash or revision,
        "source_tokenizer": str(source_tokenizer_path),
        "source_tokenizer_sha256": tokenizer_hash,
        "adapted_vocab_size": len(custom_vocab),
        "eos_token": EOT,
        "eos_token_id": 256,
        "embedding_initialization": (
            "Mean source-tokenizer subword embeddings for valid UTF-8 pieces; "
            "mean source byte embeddings for incomplete UTF-8 pieces; source EOS row for EOT."
        ),
        "byte_fallback_rows": fallback_count,
    }
    (output_dir / "model_adaptation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize Qwen embeddings for the Assignment 1 tokenizer."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--revision", help="Optional pinned Hugging Face model revision")
    parser.add_argument(
        "--source-tokenizer",
        type=Path,
        default=Path("../Assignment01/bpe-urdu-tokenizer/data/tokenizer/tokenizer.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen2.5-0.5b-urdu-bpe"))
    args = parser.parse_args()
    report = initialize_model(
        args.model,
        args.source_tokenizer,
        args.output_dir,
        revision=args.revision,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
