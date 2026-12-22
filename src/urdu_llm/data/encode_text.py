"""Encode replay text with the custom tokenizer. Author: Momena Akhtar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def encode_text_file(source: Path, tokenizer_path: Path, output: Path) -> dict[str, int | str]:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    if tokenizer.eos_token_id != 256:
        raise ValueError(f"{tokenizer_path}: expected custom EOS token id 256")

    documents = tokens = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as text_file, output.open("wb") as token_file:
        for line_number, line in enumerate(text_file, start=1):
            text = line.rstrip("\r\n")
            if not text.strip():
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            ids.append(tokenizer.eos_token_id)
            if max(ids) >= 1 << 16:
                raise ValueError(f"{source}:{line_number}: token id does not fit in uint16")
            token_file.write(np.asarray(ids, dtype="<u2").tobytes())
            documents += 1
            tokens += len(ids)

    if documents == 0:
        raise ValueError(f"{source}: no non-empty documents were found")
    report = {
        "source": str(source),
        "tokenizer": str(tokenizer_path),
        "output": str(output),
        "documents": documents,
        "tokens_including_eos": tokens,
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode a one-document-per-line text file with the custom tokenizer."
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="UTF-8 text, one document per line"
    )
    parser.add_argument(
        "--tokenizer", type=Path, required=True, help="Exported Hugging Face tokenizer"
    )
    parser.add_argument("--output", type=Path, required=True, help="Output uint16 token file")
    args = parser.parse_args()
    print(json.dumps(encode_text_file(args.source, args.tokenizer, args.output), indent=2))


if __name__ == "__main__":
    main()
