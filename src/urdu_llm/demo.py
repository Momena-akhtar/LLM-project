import argparse

import gradio as gr
import torch

from urdu_llm.sft.models import BASE, CONVERTED, generate, load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--direct", action="store_true", help="Use original Qwen as the adapter base")
    args = p.parse_args()
    model, tok = load(BASE if args.direct else CONVERTED, args.adapter)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def reply(message, history):
        messages = list(history) + [dict(role="user", content=message)]
        return generate(model, tok, messages)

    gr.ChatInterface(reply, type="messages", title="Urdu–English Assistant").launch()


if __name__ == "__main__":
    main()
