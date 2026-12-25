import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from .models import BASE, BASE_REVISION, CONVERTED, load


def examples(path, tok, control):
    rows = []
    for line in path.read_text(encoding="utf8").splitlines():
        q, a = json.loads(line)["messages"]
        prompt = tok.apply_chat_template([q], tokenize=True, add_generation_prompt=True)
        response = tok.encode(a["content"], add_special_tokens=False) + [tok.eos_token_id]
        other_prompt = control.apply_chat_template([q], tokenize=True, add_generation_prompt=True)
        other_response = control.encode(a["content"], add_special_tokens=False)
        if max(len(prompt) + len(response), len(other_prompt) + len(other_response) + 1) <= 512:
            rows.append(dict(input_ids=prompt+response, labels=[-100]*len(prompt)+response))
    if not rows:
        raise ValueError(f"No complete examples fit in {path}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["direct", "converted", "cpt"])
    p.add_argument("--cpt", help="CPT adapter directory; required for the cpt arm")
    p.add_argument("--data", type=Path, default=Path("data/sft"))
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true",
                   help="Run two optimizer steps and validate each step using the selected tokenizer.")
    args = p.parse_args()
    if args.arm == "cpt" and not args.cpt:
        p.error("Pass --cpt with the CPT adapter to fine-tune.")
    set_seed(2026)
    source = BASE if args.arm == "direct" else CONVERTED
    model, tok = load(source, args.cpt if args.arm == "cpt" else None, train=True)
    if args.arm != "cpt":
        config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            modules_to_save=["embed_tokens","lm_head"])
        model = get_peft_model(model, config)
    control = tok if args.smoke else AutoTokenizer.from_pretrained(
        CONVERTED if args.arm == "direct" else BASE,
        revision=None if args.arm == "direct" else BASE_REVISION)
    control.chat_template = tok.chat_template
    train, val = [examples(args.data/(s+".jsonl"), tok, control) for s in ("train","validation")]
    trainer = Trainer(model=model, train_dataset=train, eval_dataset=val,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True),
        args=TrainingArguments(output_dir=args.out, seed=2026, learning_rate=1e-4,
            max_steps=2 if args.smoke else 300, per_device_train_batch_size=1,
            gradient_accumulation_steps=1 if args.smoke else 8,
            per_device_eval_batch_size=1, eval_strategy="steps", eval_steps=1 if args.smoke else 50,
            save_steps=1 if args.smoke else 50, save_total_limit=2,
            logging_steps=1 if args.smoke else 10, report_to=[],
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported()))
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    trainer.save_state()
    Path(args.out, "experiment.json").write_text(json.dumps(dict(arm=args.arm, base=str(source),
        cpt=str(args.cpt) if args.arm=="cpt" else None, smoke=args.smoke, train=len(train), validation=len(val),
        dataset=json.loads((args.data/"manifest.json").read_text())), indent=2))


if __name__ == "__main__":
    main()
