"""
Fake News Detection - small front end (bonus)
Owner: Hamza

Run (from the repository root):
    streamlit run frontend/streamlit_app.py

Two modes:
  * "FastAPI backend"  -> calls the API started with `uvicorn api.app:app --port 8000`
  * "Load model directly" -> loads a model from models/<key>/ inside Streamlit (no API needed)
"""
import os
import sys
import time

import pandas as pd
import requests
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.preprocessing import build_input  # noqa: E402

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")
st.title("📰 Fake News Detector")
st.caption("DSC 311 - Basic of AI Skills · NLP track · Idea #1 Fake News Detection")

EXAMPLES = {
    "— choose an example —": ("", ""),
    "Clickbait style (likely FAKE)": (
        "WATCH: Senator Gets DESTROYED On Live TV After Lying About Healthcare",
        "This is absolutely hilarious. The senator thought nobody would notice, but the host was ready and "
        "completely humiliated him in front of millions of viewers. Twitter exploded with people laughing at him."),
    "Agency style (likely REAL)": (
        "Senate approves stopgap funding bill, averting government shutdown",
        "The U.S. Senate on Thursday approved a stopgap spending bill to keep the federal government funded through "
        "December, sending the measure to the president, who is expected to sign it, lawmakers said."),
}

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Prediction mode", ["FastAPI backend", "Load model directly"])
    api_url = st.text_input("API URL", os.getenv("API_URL", "http://127.0.0.1:8000"))

    model_keys = []
    if mode == "FastAPI backend":
        try:
            models = requests.get(f"{api_url}/models", timeout=3).json()
            model_keys = [m["key"] for m in models]
            default_idx = next((i for i, m in enumerate(models) if m["default"]), 0)
            st.success(f"API connected · {len(models)} model(s)")
        except Exception:
            st.error("API not reachable. Start it with `uvicorn api.app:app --port 8000` or switch mode.")
            default_idx = 0
    else:
        mdir = os.path.join(ROOT, "models")
        model_keys = sorted(d for d in os.listdir(mdir) if os.path.isfile(os.path.join(mdir, d, "config.json"))) \
            if os.path.isdir(mdir) else []
        default_idx = 0
        if not model_keys:
            st.error("No trained model found in models/.")
    model_key = st.selectbox("Model", model_keys, index=default_idx if model_keys else None)
    compare_all = st.checkbox("Compare all models", value=False, disabled=mode != "FastAPI backend")


@st.cache_resource(show_spinner="Loading model ...")
def load_local(key):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = os.path.join(ROOT, "models", key)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    return tok, model, torch


def predict_local(key, title, text):
    tok, model, torch = load_local(key)
    t0 = time.perf_counter()
    enc = tok(build_input(title, text), truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        p = torch.softmax(model(**enc).logits, -1)[0].tolist()
    label = "FAKE" if p[1] >= p[0] else "REAL"
    return {"label": label, "confidence": max(p), "probabilities": {"REAL": p[0], "FAKE": p[1]},
            "model": key, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


choice = st.selectbox("Try an example", list(EXAMPLES))
ex_title, ex_text = EXAMPLES[choice]
title = st.text_input("Headline (optional)", ex_title)
text = st.text_area("Article text", ex_text, height=200)

if st.button("Check article", type="primary", disabled=not model_key):
    if len(text.split()) < 5:
        st.warning("Please enter at least 5 words of article text.")
    else:
        try:
            if mode == "FastAPI backend":
                r = requests.post(f"{api_url}/predict", json={"title": title or None, "text": text, "model": model_key},
                                  timeout=60)
                if r.status_code != 200:
                    st.error(f"API error {r.status_code}: {r.json().get('detail')}")
                    st.stop()
                res = r.json()
            else:
                res = predict_local(model_key, title, text)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        fake = res["label"] == "FAKE"
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", ("🚨 " if fake else "✅ ") + res["label"])
        c2.metric("Confidence", f"{res['confidence'] * 100:.1f}%")
        c3.metric("Latency", f"{res['latency_ms']} ms")
        st.progress(float(res["probabilities"]["FAKE"]), text=f"P(FAKE) = {res['probabilities']['FAKE']:.3f}")
        st.caption(f"Model: {res['model']}")

        if compare_all and mode == "FastAPI backend":
            rows = requests.post(f"{api_url}/predict/compare", json={"title": title or None, "text": text},
                                 timeout=120).json()
            df = pd.DataFrame([{"model": x["model"], "prediction": x["label"],
                                "P(FAKE)": x["probabilities"]["FAKE"], "latency (ms)": x["latency_ms"]} for x in rows])
            st.subheader("All models")
            st.dataframe(df, hide_index=True, use_container_width=True)

st.divider()
st.caption("⚠️ Educational project. The models were trained on ISOT (US political news, 2016-2017) and can be "
           "wrong on other topics or periods - always verify with trusted sources.")
