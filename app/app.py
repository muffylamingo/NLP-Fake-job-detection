"""Faz 9: Gradio demo. Paste a job posting, get a fraud probability and the reasons.

Run from the repo root:  python app/app.py   ->  http://127.0.0.1:7860

Models (all trained on EMSCAD 2012-2014, thresholds chosen on EMSCAD validation):
  M1 TF-IDF + LR          explanation is exact (n-gram contributions)
  M3 DistilBERT           text only, no explanation shown
  M4 DistilBERT + meta    text + metadata fields, no explanation shown
"""
import os
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr
import joblib
import pandas as pd

from src.explain import contributions, explain_linear_both
from src.preprocess import build_text, meta_prefix

MODELS = {
    "M1 TF-IDF + Logistic Regression (explained)": ("m1_tfidf_lr", "sklearn"),
    "M3 DistilBERT (text only)": ("m3_distilbert", "hf"),
    "M3 DistilBERT + LoRA (1.09% of parameters trained)": ("m3_distilbert_lora", "hf"),
    "M4 DistilBERT + metadata": ("m4_distilbert_meta", "hf"),
}
# Only offer models that exist locally (on Colab only M1 is trained; transformers are optional).
MODELS = {k: v for k, v in MODELS.items()
          if (ROOT / "models" / (f"{v[0]}.joblib" if v[1] == "sklearn" else v[0])).exists()}
EMPLOYMENT_TYPES = ["unknown", "Full-time", "Part-time", "Contract", "Temporary", "Other"]
THRESHOLDS = pd.read_csv(ROOT / "results/results_table.csv").set_index("model")["threshold"].to_dict()
NOTE = ("**Note.** These models were trained on job postings from 2012-2014. On a test set of modern "
        "scams (crypto task scams, chat-app interviews, upfront fees) they caught only 9-24% of "
        "the scams. A low score does not prove that a posting is safe.")


@lru_cache(maxsize=None)
def load(run, kind):
    if kind == "sklearn":
        return joblib.load(ROOT / "models" / f"{run}.joblib")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "models" / run)
    model = AutoModelForSequenceClassification.from_pretrained(ROOT / "models" / run, use_kernels=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tok, model.to(device).eval(), device


def hf_prob(run, text):
    import torch
    tok, model, device = load(run, "hf")
    enc = tok([text], truncation=True, max_length=512, return_tensors="pt").to(device)
    with torch.no_grad():
        return float(torch.softmax(model(**enc).logits.float(), dim=-1)[0, 1])


def highlight(pipeline, text):
    """Split the model input into words and colour each by its M1 contribution."""
    c = contributions(pipeline, text)
    out = []
    for word in text.split(" "):
        key = word.lower().strip(".,;:!?()[]\"'")
        v = c.get(key, 0.0)
        out.append((word + " ", "fraud" if v > 0.02 else "legit" if v < -0.02 else None))
    return out


def predict(model_name, title, company, description, requirements, benefits,
            logo, remote, salary_given, questions, employment_type):
    fields = [title, company, description, requirements, benefits]
    if not any(f and f.strip() for f in fields):
        return {}, "Paste at least a title or a description.", []
    row = {"title": title, "company_profile": company or None, "description": description,
           "requirements": requirements or None, "benefits": benefits or None,
           "has_company_logo": int(logo), "telecommuting": int(remote),
           "has_questions": int(questions), "salary_range": "given" if salary_given else None,
           "employment_type": None if employment_type == "unknown" else employment_type}
    text = build_text(row)
    run, kind = MODELS[model_name]
    thr = THRESHOLDS[run]
    if kind == "sklearn":
        pipe = load(run, kind)
        prob = float(pipe.predict_proba([text])[0, 1])
    else:
        prob = hf_prob(run, meta_prefix(row) + text if run == "m4_distilbert_meta" else text)

    verdict = "FRAUDULENT" if prob >= thr else "legitimate"
    lines = [f"### Decision: **{verdict}**",
             f"Fraud probability {prob:.1%}; this model flags a posting at {thr:.1%} or more "
             "(threshold chosen on the EMSCAD validation set)."]
    spans = []
    if kind == "sklearn":
        f_words, l_words = explain_linear_both(pipe, text, k=6)
        fmt = lambda ws: ", ".join(f"`{g}`" for g, _ in ws) or "none"
        lines += ["", "**Phrases pushing towards fraudulent:** " + fmt(f_words),
                  "", "**Phrases pushing towards legitimate:** " + fmt(l_words)]
        spans = highlight(pipe, text)
    else:
        lines += ["", "_Word-level reasons are shown for M1 only. For transformers see the SHAP "
                      "examples in results/figures/._"]
    lines += ["", NOTE]
    return {"fraudulent": prob, "legitimate": 1 - prob}, "\n".join(lines), spans


def examples():
    st = pd.read_csv(ROOT / "data/stress_test/stress_test.csv")
    m1 = next(iter(MODELS))
    picks = [st[st.job_id == j].iloc[0] for j in ["ST-116", "ST-002", "ST-159"] if (st.job_id == j).any()]
    f = lambda v: "" if pd.isna(v) else str(v)
    return [[m1, f(r.title), f(r.company_profile), f(r.description), f(r.requirements),
             f(r.benefits), bool(r.has_company_logo), bool(r.telecommuting),
             not pd.isna(r.salary_range), bool(r.has_questions),
             f(r.employment_type) or "unknown"] for r in picks]


def build():
    with gr.Blocks(title="Fake job posting detector") as demo:
        gr.Markdown("# Fake job posting detector\nPaste a job posting. The model returns a fraud "
                    "probability and, for M1, the phrases behind the decision.")
        with gr.Row():
            with gr.Column(scale=3):
                model = gr.Dropdown(list(MODELS), value=next(iter(MODELS)), label="Model")
                title = gr.Textbox(label="Title")
                company = gr.Textbox(label="Company profile", lines=2)
                description = gr.Textbox(label="Description", lines=6)
                requirements = gr.Textbox(label="Requirements", lines=2)
                benefits = gr.Textbox(label="Benefits", lines=2)
                with gr.Accordion("Metadata (used by M4)", open=False):
                    with gr.Row():
                        logo = gr.Checkbox(label="Company logo")
                        remote = gr.Checkbox(label="Remote")
                        salary = gr.Checkbox(label="Salary given")
                        questions = gr.Checkbox(label="Screening questions")
                    etype = gr.Dropdown(EMPLOYMENT_TYPES, value="unknown", label="Employment type")
                button = gr.Button("Analyse", variant="primary")
            with gr.Column(scale=2):
                label = gr.Label(label="Prediction", num_top_classes=2)
                reason = gr.Markdown()
                spans = gr.HighlightedText(label="M1 view of the text (red = fraud, blue = legit)",
                                           color_map={"fraud": "#f47230", "legit": "#257de0"},
                                           show_legend=True, combine_adjacent=True)
        inputs = [model, title, company, description, requirements, benefits,
                  logo, remote, salary, questions, etype]
        button.click(predict, inputs, [label, reason, spans])
        gr.Examples(examples(), inputs, label="Examples from the modern stress-test set")
    return demo


if __name__ == "__main__":
    on_colab = "COLAB_RELEASE_TAG" in os.environ or os.environ.get("GRADIO_SHARE") == "1"
    if on_colab:   # Colab cannot open localhost: Gradio creates a temporary public link instead
        build().launch(share=True)
    else:
        build().launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)))
