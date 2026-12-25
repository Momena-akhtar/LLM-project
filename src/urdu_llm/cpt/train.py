"""Continually pre-train the bilingual model on mixed text. Author: Momena Akhtar."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from transformers.trainer_utils import get_last_checkpoint


class TokenWindowDataset(Dataset):
    """Sample fixed-length next-token examples from one or two memory-mapped streams."""

    def __init__(
        self,
        urdu_path: Path,
        english_path: Path | None,
        *,
        block_size: int,
        samples: int,
        urdu_fraction: float,
        seed: int,
    ) -> None:
        self.urdu = self._open_stream(urdu_path, block_size)
        self.english = self._open_stream(english_path, block_size) if english_path else None
        if self.english is None and urdu_fraction != 1.0:
            raise ValueError("An English token stream is required when Urdu fraction is below 1")
        if not 0 < urdu_fraction <= 1:
            raise ValueError("Urdu fraction must be in (0, 1]")
        self.block_size = block_size
        self.samples = samples
        self.urdu_fraction = urdu_fraction
        self.seed = seed

    @staticmethod
    def _open_stream(path: Path, block_size: int) -> np.memmap:
        if not path.is_file():
            raise FileNotFoundError(f"Token stream not found: {path}")
        stream = np.memmap(path, dtype="<u2", mode="r")
        if len(stream) <= block_size:
            raise ValueError(f"{path}: needs more than {block_size} tokens")
        return stream

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + index)
        use_urdu = self.english is None or rng.random() < self.urdu_fraction
        stream = self.urdu if use_urdu else self.english
        assert stream is not None
        start = rng.randrange(0, len(stream) - self.block_size)
        window = np.asarray(stream[start : start + self.block_size + 1], dtype=np.int64)
        values = torch.from_numpy(window)
        # Qwen shifts causal labels internally.
        return {"input_ids": values[:-1], "labels": values[:-1]}


def _perplexity(loss: float) -> float | None:
    return math.exp(loss) if loss < 700 else None


def _save_metrics(path: Path, phase: str, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing[phase] = {
        **metrics,
        "perplexity": _perplexity(float(metrics["eval_loss"])),
    }
    path.write_text(json.dumps(existing, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_cpt(
    *,
    model_path: Path,
    urdu_train: Path,
    english_train: Path,
    urdu_validation: Path,
    output_dir: Path,
    urdu_fraction: float = 0.75,
    block_size: int = 1024,
    max_steps: int = 1000,
    samples: int = 100_000,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    eval_samples: int = 512,
    eval_steps: int = 100,
    seed: int = 2026,
    bf16: bool = False,
    fp16: bool = False,
    allow_cpu: bool = False,
) -> None:
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError(
            "No CUDA GPU is available. Use a GPU runtime for CPT; pass --allow-cpu only "
            "for a slow smoke test."
        )
    if bf16 and fp16:
        raise ValueError("Choose at most one of --bf16 and --fp16")
    if block_size < 1 or samples < 1 or eval_samples < 1 or max_steps < 1:
        raise ValueError("Block size, sample counts, and max steps must be positive")
    if batch_size < 1 or gradient_accumulation_steps < 1 or eval_steps < 1:
        raise ValueError("Batch size, gradient accumulation, and evaluation steps must be positive")
    if bf16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The available CUDA GPU does not support bfloat16")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.vocab_size != 50_000 or tokenizer.eos_token_id != 256:
        raise ValueError(
            f"{model_path}: expected the exported 50,000-token tokenizer with EOS id 256"
        )
    train_dataset = TokenWindowDataset(
        urdu_train,
        english_train,
        block_size=block_size,
        samples=samples,
        urdu_fraction=urdu_fraction,
        seed=seed,
    )
    validation_dataset = TokenWindowDataset(
        urdu_validation,
        None,
        block_size=block_size,
        samples=eval_samples,
        urdu_fraction=1.0,
        seed=seed + 1,
    )

    from transformers import set_seed
    set_seed(seed)
    model_dtype = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=model_dtype)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            modules_to_save=["embed_tokens", "lm_head"],
            bias="none",
        ),
    )
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        weight_decay=0.01,
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=bf16,
        fp16=fp16,
        seed=seed,
        data_seed=seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=default_data_collator,
        processing_class=tokenizer,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "cpt_metrics.json"
    last_checkpoint = get_last_checkpoint(str(output_dir))
    objective = output_dir / "objective.txt"
    if (last_checkpoint or metrics_path.exists()) and not objective.exists():
        raise ValueError("Legacy CPT objective detected. Choose a fresh output directory.")
    objective.write_text("next-token; Qwen shifts labels internally\n", encoding="utf-8")
    if last_checkpoint is None:
        initial_metrics = trainer.evaluate()
        _save_metrics(metrics_path, "before_cpt", initial_metrics)
    trainer.train(resume_from_checkpoint=last_checkpoint)
    final_metrics = trainer.evaluate()
    _save_metrics(metrics_path, "after_cpt", final_metrics)
    model.config.use_cache = True
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    run_config = {
        "model": str(model_path),
        "urdu_train": str(urdu_train),
        "english_train": str(english_train),
        "urdu_validation": str(urdu_validation),
        "urdu_fraction": urdu_fraction,
        "block_size": block_size,
        "max_steps": max_steps,
        "samples": samples,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "eval_samples": eval_samples,
        "eval_steps": eval_steps,
        "seed": seed,
        "bf16": bf16,
        "fp16": fp16,
        "adapter": "LoRA; custom input embeddings and lm_head saved with the adapter",
    }
    (output_dir / "cpt_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Continually pre-train the adapted model on mixed Urdu-English text."
    )
    parser.add_argument("--model", type=Path, default=Path("outputs/qwen2.5-0.5b-urdu-bpe"))
    parser.add_argument(
        "--urdu-train",
        type=Path,
        default=Path("../Assignment01/bpe-urdu-tokenizer/data/tokenized/train.bin"),
    )
    parser.add_argument(
        "--english-train",
        type=Path,
        default=Path("data/tokenized/english_replay.bin"),
    )
    parser.add_argument(
        "--urdu-validation",
        type=Path,
        default=Path("../Assignment01/bpe-urdu-tokenizer/data/tokenized/val.bin"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cpt-qwen-urdu-bpe"))
    parser.add_argument("--urdu-fraction", type=float, default=0.75)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--fp16", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    run_cpt(
        model_path=args.model,
        urdu_train=args.urdu_train,
        english_train=args.english_train,
        urdu_validation=args.urdu_validation,
        output_dir=args.output_dir,
        urdu_fraction=args.urdu_fraction,
        block_size=args.block_size,
        max_steps=args.max_steps,
        samples=args.samples,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        eval_samples=args.eval_samples,
        eval_steps=args.eval_steps,
        seed=args.seed,
        bf16=args.bf16,
        fp16=args.fp16,
        allow_cpu=args.allow_cpu,
    )


if __name__ == "__main__":
    main()
