import argparse
import json
from pathlib import Path

import torch
from urdu_llm.sft.models import BASE, CONVERTED, INSTRUCT, generate, load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["base", "instruct", "direct", "converted", "cpt"])
    p.add_argument("--adapter")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if bool(args.adapter) != (args.model in {"direct", "converted", "cpt"}):
        p.error("Supply --adapter for SFT arms only.")
    source = {"base": BASE, "direct": BASE, "instruct": INSTRUCT}.get(args.model, CONVERTED)
    model, tok = load(source, args.adapter)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prompts = Path("data/evaluation/prompts.jsonl").read_text(encoding="utf8").splitlines()
    with args.out.open("w", encoding="utf8") as f:
        for line in prompts:
            row = json.loads(line)
            answer = generate(model, tok, [dict(role="user", content=row["prompt"])])
            print(json.dumps(dict(**row, answer=answer, model=args.model, adapter=args.adapter),
                             ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    main()
