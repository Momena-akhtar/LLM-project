from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("urdu-llm-cpt/outputs")
CONVERTED = ROOT / "qwen2.5-0.5b-urdu-bpe"
CPT = ROOT / "cpt-qwen-urdu-bpe"
BASE = "Qwen/Qwen2.5-0.5B"
BASE_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
INSTRUCT = BASE + "-Instruct"
# Literal role headers also work with the Assignment 1 byte vocabulary.
TEMPLATE = "{% for m in messages %}{{ m['role'] | capitalize + ': ' + m['content'] + eos_token + '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}"


def load(source, adapter=None, train=False):
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    revision = BASE_REVISION if source == BASE else None
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, revision=revision)
    tok = AutoTokenizer.from_pretrained(adapter or source, revision=None if adapter else revision)
    if str(source) != INSTRUCT:
        tok.chat_template = TEMPLATE
    tok.pad_token = tok.eos_token
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    return model, tok


def generate(model, tok, messages, limit=160):
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    budget = min(4096, model.config.max_position_embeddings) - limit
    data = torch.tensor([ids[-budget:]], device=model.device)
    with torch.inference_mode():
        output = model.generate(data, attention_mask=torch.ones_like(data), do_sample=False,
                                max_new_tokens=limit, pad_token_id=tok.pad_token_id)
    return tok.decode(output[0, data.shape[1]:], skip_special_tokens=True).strip()
