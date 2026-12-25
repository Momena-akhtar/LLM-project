"""Build the four-page interim report from archived logs and available judge summaries."""
import json
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT/"urdu-llm-cpt/outputs/cpt-qwen-urdu-bpe"
EVAL = ROOT/"outputs/evaluations"
doc = fitz.open()


def page(title, subtitle):
    p = doc.new_page(width=595, height=842)
    p.insert_text((48, 53), "BILINGUAL LANGUAGE MODEL    /    SEMESTER PROJECT", fontsize=10)
    p.insert_text((48, 102), title, fontsize=25, color=(0.05, 0.25, 0.36))
    p.insert_text((48, 130), subtitle, fontsize=11)
    p.insert_text((48, 806), f"Urdu-English adaptation of Qwen2.5-0.5B    |    {len(doc)}")
    return p


def block(p, y, title, body, height=120):
    p.insert_text((48, y), title, fontsize=15)
    space = p.insert_textbox(fitz.Rect(48,y+13,545,y+height), body,
                             fontsize=11, lineheight=1.45)
    if space < 0:
        raise ValueError(f"Report section overflow: {title}")


p = page("Corpus and model", "Coursework artifact and experiment design")
block(p,180,"Research questions",
      "Does increasing the Urdu fraction change English instruction following? Does continued pretraining improve bilingual instruction following over direct instruction tuning? The inherited run covers one data mixture. Answering either question requires matched downstream measurements.")
block(p,335,"Document-level split",
      "The Assignment 1 data card reports 420,656 training documents, 4,450 validation documents and 4,415 test documents. Splitting was stratified by source with seed 2026. The collection includes Urdu news, blogs, Wikimedia text and CC-100. The training stream occupies 331,861,194 bytes as little-endian uint16 IDs.")
block(p,500,"Vocabulary transfer",
      "The handoff uses 50,000 Urdu BPE entries. Each new input row starts from corresponding Qwen subword embeddings. Incomplete UTF-8 tokens use source byte embeddings. EOS maps to ID 256. This design changes the vocabulary and requires the converted checkpoint even when only an adapter is distributed.")
block(p,660,"English replay",
      "WikiText-103 supplies the English stream. The handoff records about 199.9 million replay tokens available for sampling. Sampling chooses a language per training window, with Urdu probability 0.75 in the archived run.")

p = page("Continued pretraining", "Historical training trace from the supplied checkpoint")
log = json.loads((HANDOFF/"trainer_state.json").read_text())["log_history"]
for field, color in [("loss",(0.12,0.4,0.55)),("eval_loss",(0.82,0.36,0.1))]:
    points = [(68+0.46*r["step"], 460-40*(r[field]-4)) for r in log if field in r]
    p.draw_polyline(points,color=color,width=1.8)
p.draw_line((68,170),(68,460))
p.draw_line((68,460),(535,460))
for n in (4,6,8,10):
    p.insert_text((48,463-40*(n-4)),str(n))
for step in (0,500,1000):
    p.insert_text((65+0.46*step,480),str(step))
p.insert_text((68,505),"Optimizer step     |     Blue: training loss     Orange: validation loss")
block(p,550,"Run conditions",
      "LoRA rank 8, alpha 16 and dropout 0.05 covered attention and MLP projections. A 1,024-token context, batch size 2 and 8 accumulation steps gave 16 windows per update. The run completed 1,000 updates in 4.05 hours on a TITAN Xp.")
block(p,680,"Interpretation",
      "Archived validation loss fell from 10.9111 to 5.1683. The dataset shifted labels before Qwen's internal shift. Exponentiating these losses gives 54,781.72 and 175.62 for the archived objective. Standard next-token perplexity requires rescoring the same validation windows.")

p = page("Instruction tuning", "Controlled arms and evaluation protocol")
block(p,180,"Bilingual instruction data",
      "The preparation script selects English and Urdu human instruction-response pairs from Cohere's Aya dataset. It deduplicates normalized questions, creates a deterministic split and records source revision, split hashes and language counts. Both tokenizers must fit the complete example within 512 tokens.")
block(p,340,"SFT comparisons",
      "Direct SFT uses the original Qwen vocabulary. Converted-base SFT provides a tokenizer-matched comparison for CPT+SFT. CPT+SFT continues the supplied adapter and its input and output weights. All three use response-only labels, seed 2026, 300 updates, effective batch size 8 and learning rate 0.0001.")
block(p,500,"Generation and judging",
      "The test bank contains 54 original prompts. Each of the six combinations of task and prompt language has nine items. Candidates generate greedily with a 160-token limit. An independent 7B instruction checkpoint scores correctness, completeness, fidelity, format and language on a five-point scale without candidate identity.")
block(p,660,"Replay ablation",
      "The corrected CPT trainer supports paired 75% and 80% Urdu runs. Both start at the same converted base with the same seed, steps and precision. Compare the resulting models after identical SFT. English and Urdu QA and summary scores measure language retention more directly than the mixed translation aggregate.")

p = page("Evaluation record", "Results from files available when this report was built")
summaries = sorted(EVAL.glob("*.summary.json"))
table = []
for path in summaries:
    data = json.loads(path.read_text())
    table.append(f"{path.name.split('.')[0]}      {data['overall']['mean']:.2f}      {data['en']['mean']:.2f}      {data['ur']['mean']:.2f}")
block(p,180,"Judge scores",
      ("Model / overall / English prompts / Urdu prompts\n"+"\n".join(table)) if table else
      "No completed judge summaries are available. The baseline, direct-SFT, converted-base SFT and CPT+SFT rankings are pending.",190)
block(p,400,"Qualitative evidence",
      "Per-prompt score files preserve the actual generations. Failure analysis should quote a response, identify the violated requirement and compare the same prompt across models. No generated responses were available for analysis in the initial handoff.")
block(p,555,"Reproducibility and limitations",
      "The original held-out val.bin is missing from the workspace. Standard perplexity and controlled ratio training depend on recovering this file. The archived run cannot serve as the corrected 75% arm. The evaluation bank is small, parallel QA items are related, and a judge from the same model family may favor some response styles.")
block(p,705,"Evidence files",
      "Assignment 1 DATA_CARD.md; CPT run_summary.json, trainer_state.json and cpt_metrics.json; data/evaluation/prompts.jsonl; EXPERIMENTS.md.")
doc.save(Path(__file__).with_name("technical-report.pdf"))
