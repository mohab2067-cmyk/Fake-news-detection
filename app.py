"""
Fake News Detection - FastAPI backend (bonus)
Owner: Hager

Serves the fine-tuned models saved in models/<model_key>/ (and the TF-IDF baseline).

Run (from the repository root):
    uvicorn api.app:app --reload --port 8000
Then open:
    http://127.0.0.1:8000/docs   -> Swagger UI (test every endpoint)
    http://127.0.0.1:8000/live   -> real-time client (results while you type)

Environment variables (optional):
    MODELS_DIR     folder with the trained models          (default: models)
    LOAD_MODELS    comma-separated model keys to load      (default: every model found)
    DEFAULT_MODEL  model used when the request gives none  (default: results/best_model.txt or first loaded)
"""
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.preprocessing import build_input  # noqa: E402  (same cleaning as training)

MODELS_DIR = os.getenv("MODELS_DIR", os.path.join(ROOT, "models"))
MAX_LEN = 128
LABELS = ["REAL", "FAKE"]
KNOWN_MODELS = {
    "distilbert": "DistilBERT (distilbert-base-uncased)",
    "bert_base": "BERT-base (bert-base-uncased)",
    "roberta": "RoBERTa-base (roberta-base)",
    "electra_small": "ELECTRA-small (google/electra-small-discriminator)",
    "deberta_v3_small": "DeBERTa-v3-small (microsoft/deberta-v3-small)",
    "minilm": "MiniLM (microsoft/MiniLM-L12-H384-uncased)",
    "baseline_tfidf_lr": "TF-IDF + Logistic Regression (baseline)",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Filled ONCE at startup (never on each request)
REGISTRY: Dict[str, dict] = {}
DEFAULT_MODEL: Optional[str] = None


def _load_transformer(key: str, path: str) -> dict:
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE).eval()
    return {"kind": "transformer", "tokenizer": tok, "model": model,
            "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}


def _load_baseline(path: str) -> dict:
    import joblib
    return {"kind": "sklearn", "pipeline": joblib.load(path), "params_millions": None}


def load_models():
    global DEFAULT_MODEL
    wanted = [k.strip() for k in os.getenv("LOAD_MODELS", "").split(",") if k.strip()] or list(KNOWN_MODELS)
    for key in wanted:
        folder = os.path.join(MODELS_DIR, key)
        joblib_file = os.path.join(MODELS_DIR, f"{key}.joblib")
        try:
            if os.path.isfile(os.path.join(folder, "config.json")):
                REGISTRY[key] = _load_transformer(key, folder)
            elif os.path.isfile(joblib_file):
                REGISTRY[key] = _load_baseline(joblib_file)
            else:
                continue
            REGISTRY[key]["description"] = KNOWN_MODELS.get(key, key)
            print(f"[startup] loaded {key}")
        except Exception as e:  # a broken model folder should not stop the server
            print(f"[startup] could not load {key}: {e}")

    best_file = os.path.join(ROOT, "results", "best_model.txt")
    best = open(best_file).read().strip() if os.path.exists(best_file) else None
    DEFAULT_MODEL = os.getenv("DEFAULT_MODEL") or (best if best in REGISTRY else None) \
        or next((k for k in REGISTRY if REGISTRY[k]["kind"] == "transformer"), None) or next(iter(REGISTRY), None)
    print(f"[startup] {len(REGISTRY)} model(s) ready on {DEVICE}; default = {DEFAULT_MODEL}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield
    REGISTRY.clear()


app = FastAPI(
    title="Fake News Detection API",
    description="DSC 311 - Basic of AI Skills project (NLP track, Fake News Detection). "
                "Send a news article (title and/or text) and get REAL / FAKE with a confidence score. "
                "You can choose which of the compared models to use.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------- schemas ----------------
class NewsIn(BaseModel):
    text: str = Field(..., min_length=20, max_length=50_000,
                      description="Article body (or the full article). At least 20 characters.",
                      examples=["The president announced on Tuesday that the government will increase funding "
                                "for public schools, according to a statement released by the White House."])
    title: Optional[str] = Field(None, max_length=500, description="Optional headline")
    model: Optional[str] = Field(None, description="Model key (see GET /models). Empty = best model.",
                                 examples=["distilbert"])

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if len(v.split()) < 5:
            raise ValueError("text must contain at least 5 words")
        return v


class BatchIn(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=32, description="1 to 32 articles")
    model: Optional[str] = None


class PredictionOut(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model: str
    latency_ms: float


# ---------------- inference ----------------
def _resolve_model(name: Optional[str]) -> str:
    if not REGISTRY:
        raise HTTPException(503, "No model is loaded. Put trained models in the models/ folder and restart the server.")
    key = name or DEFAULT_MODEL
    if key not in REGISTRY:
        raise HTTPException(404, f"Model '{key}' is not available. Available models: {sorted(REGISTRY)}")
    return key


def _predict(texts: List[str], key: str) -> List[List[float]]:
    entry = REGISTRY[key]
    if entry["kind"] == "sklearn":
        pipe = entry["pipeline"]
        if hasattr(pipe, "predict_proba"):
            return pipe.predict_proba(texts).tolist()
        import numpy as np
        s = 1 / (1 + np.exp(-pipe.decision_function(texts)))
        return [[1 - p, p] for p in s]
    tok, model = entry["tokenizer"], entry["model"]
    enc = tok(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits.float(), dim=-1)
    return probs.cpu().tolist()


def _format(p: List[float], key: str, latency: float) -> PredictionOut:
    idx = int(p[1] >= p[0])
    return PredictionOut(label=LABELS[idx], confidence=round(p[idx], 4),
                         probabilities={"REAL": round(p[0], 4), "FAKE": round(p[1], 4)},
                         model=key, latency_ms=round(latency, 2))


# ---------------- endpoints ----------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", tags=["service"])
def health():
    """Service status: loaded models, device and default model."""
    return {"status": "ok" if REGISTRY else "no_models_loaded", "device": str(DEVICE),
            "models_loaded": sorted(REGISTRY), "default_model": DEFAULT_MODEL}


@app.get("/models", tags=["service"])
def list_models():
    """Models that can be selected with the `model` field."""
    return [{"key": k, "description": v["description"], "type": v["kind"],
             "params_millions": v["params_millions"], "default": k == DEFAULT_MODEL}
            for k, v in REGISTRY.items()]


@app.post("/predict", response_model=PredictionOut, tags=["prediction"])
def predict(item: NewsIn):
    """Classify one article as REAL or FAKE."""
    key = _resolve_model(item.model)
    text = build_input(item.title or "", item.text)
    if len(text.split()) < 5:
        raise HTTPException(422, "After cleaning (URLs, handles, datelines removed) the text is too short.")
    t0 = time.perf_counter()
    probs = _predict([text], key)[0]
    return _format(probs, key, (time.perf_counter() - t0) * 1000)


@app.post("/predict/batch", response_model=List[PredictionOut], tags=["prediction"])
def predict_batch(item: BatchIn):
    """Classify up to 32 articles in one call."""
    key = _resolve_model(item.model)
    texts = [build_input("", t) for t in item.texts]
    bad = [i for i, t in enumerate(texts) if len(t.split()) < 5]
    if bad:
        raise HTTPException(422, f"Texts at positions {bad} are empty or shorter than 5 words.")
    t0 = time.perf_counter()
    probs = _predict(texts, key)
    lat = (time.perf_counter() - t0) * 1000 / len(texts)
    return [_format(p, key, lat) for p in probs]


@app.post("/predict/compare", tags=["prediction"])
def predict_all_models(item: NewsIn):
    """Run the same article through every loaded model (useful for the demo)."""
    text = build_input(item.title or "", item.text)
    out = []
    for key in REGISTRY:
        t0 = time.perf_counter()
        out.append(_format(_predict([text], key)[0], key, (time.perf_counter() - t0) * 1000))
    return out


@app.get("/live", include_in_schema=False)
def live_client():
    """Real-time client page (frontend/live_client.html)."""
    return FileResponse(os.path.join(ROOT, "frontend", "live_client.html"))
