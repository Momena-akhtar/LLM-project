"""Measure standard next-token loss on the original validation windows."""
import argparse
import json
import math
from pathlib import Path

import torch
from urdu_llm.cpt.train import TokenWindowDataset
from urdu_llm.sft.models import CONVERTED, load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("validation", type=Path)
    p.add_argument("--adapter", required=True, help="CPT adapter directory")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    windows = TokenWindowDataset(args.validation, None, block_size=1024, samples=512,
                                 urdu_fraction=1.0, seed=2027)
    result = {}
    for phase, adapter in [("before", None), ("after", args.adapter)]:
        model, _ = load(CONVERTED, adapter)
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        losses = []
        with torch.inference_mode():
            for i in range(len(windows)):
                ids = windows[i]["input_ids"].unsqueeze(0).to(model.device)
                losses.append(model(input_ids=ids, labels=ids, use_cache=False).loss.item())
        loss = sum(losses)/len(losses)
        result[phase] = dict(loss=loss, perplexity=math.exp(loss), predicted_tokens=512*1023)
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
