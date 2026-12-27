"""Reload a saved SFT adapter from disk, check its validation loss and generate one reply per language."""
import argparse
import json
import math
from pathlib import Path

import torch

from urdu_llm.sft.models import BASE, CONVERTED, generate, load

PROMPTS = {"ur": "پاکستان کا دارالحکومت کون سا شہر ہے؟", "en": "Name three primary colours."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("adapter", type=Path)
    p.add_argument("--direct", action="store_true", help="The adapter sits on original Qwen")
    args = p.parse_args()
    state = json.loads((args.adapter / "trainer_state.json").read_text())
    losses = [r["eval_loss"] for r in state["log_history"] if "eval_loss" in r]
    if not losses or not all(math.isfinite(x) for x in losses):
        raise SystemExit(f"Validation loss missing or not finite: {losses}")
    model, tok = load(BASE if args.direct else CONVERTED, str(args.adapter))
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    replies = {lang: generate(model, tok, [dict(role="user", content=q)], limit=60) for lang, q in PROMPTS.items()}
    result = dict(adapter=str(args.adapter), eval_losses=losses, steps=state.get("global_step"),
                  prompts=PROMPTS, replies=replies)
    (args.adapter / "reload_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
