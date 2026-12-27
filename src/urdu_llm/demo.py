"""Gradio chat interface for the bilingual Urdu-English assistant."""
import argparse
from pathlib import Path

import gradio as gr

EXAMPLES = [
    "پاکستان کا دارالحکومت کون سا شہر ہے؟",
    "لائبریری کی فہرست سے قاری کو کیا مدد ملتی ہے؟",
    "ایک جملے میں خلاصہ لکھیں۔ خشک مہینے میں کسانوں نے پانی کا پمپ مل کر استعمال کیا۔ ہر خاندان نے روزانہ دو گھنٹے پانی لیا۔",
    "Name three primary colours.",
    "Summarize in one sentence. The bakery tried paper bags for a week. Customers liked them but asked for stronger handles.",
    "Summarize in one sentence. The bus route now stops at the market. The extra stop adds five minutes to the journey.",
]

HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap" rel="stylesheet">'
)

# Each message takes its direction from its first letter, so Urdu reads right to left and
# English left to right in the same conversation. Latin text uses the theme font and Urdu
# falls back to Nastaliq.
CSS = """
.gradio-container { max-width: 860px !important; margin: auto; }
#chat .message, #chat .message *, #prompt textarea {
  unicode-bidi: plaintext; text-align: start;
  font-family: var(--font), "Noto Nastaliq Urdu", serif;
}
#chat .message { line-height: 2.1; font-size: 16px; }
#prompt textarea { line-height: 1.9; font-size: 16px; }
.examples button, .examples .example { unicode-bidi: plaintext; font-family: var(--font), "Noto Nastaliq Urdu", serif; }
#about { font-size: 14px; color: var(--body-text-color-subdued); }
"""


def build_ui(reply, model_label):
    with gr.Blocks(title="Urdu-English Assistant", css=CSS, head=HEAD,
                   theme=gr.themes.Default(primary_hue="slate", neutral_hue="slate")) as ui:
        gr.Markdown("## Urdu-English Assistant")
        gr.Markdown(
            "Qwen2.5-0.5B with a 50,000-token Urdu vocabulary, continual pre-training on Urdu "
            "and English text, and bilingual instruction tuning. "
            f"Model: **{model_label}**. Greedy decoding, up to 160 new tokens.",
            elem_id="about",
        )
        gr.ChatInterface(
            reply,
            type="messages",
            chatbot=gr.Chatbot(elem_id="chat", type="messages", height=480, show_label=False,
                               show_copy_button=True),
            textbox=gr.Textbox(elem_id="prompt", placeholder="Ask in Urdu or English",
                               show_label=False, submit_btn=True),
            examples=EXAMPLES,
            cache_examples=False,
        )
    return ui


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--direct", action="store_true", help="Use original Qwen as the adapter base")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    import torch

    from urdu_llm.sft.models import BASE, CONVERTED, generate, load

    model, tok = load(BASE if args.direct else CONVERTED, args.adapter)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def reply(message, history):
        messages = [dict(role=m["role"], content=m["content"]) for m in history]
        return generate(model, tok, messages + [dict(role="user", content=message)])

    build_ui(reply, Path(args.adapter).name).launch(server_port=args.port)


if __name__ == "__main__":
    main()
