"""Phase 8 — Gemini LLM client (primary provider, Dani's choice).
Calls Google's Generative Language API directly via httpx — no heavy SDK.
If no key is configured, returns (None, reason) and the orchestrator falls
back to the rule-based router + real backend tools. Core ML never needs a key.
The key is read ONLY from settings (.env), never logged, never sent anywhere
except Google's API.
"""
from __future__ import annotations

import httpx

from app.core.config import settings

INTENTS = ["analyze", "preprocess", "train", "evaluate", "explain", "deploy", "chat"]


def gemini_available() -> bool:
    return bool(settings.gemini_api_key)


def gemini_generate(prompt: str, timeout: float = 30.0) -> tuple[str | None, str | None]:
    """Returns (text, error). error is None on success."""
    if not settings.gemini_api_key:
        return None, "Gemini API key is not configured. Set GEMINI_API_KEY in backend .env (get one at https://aistudio.google.com/app/apikey)."
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.post(url, params={"key": settings.gemini_api_key},
                            json={"contents": [{"parts": [{"text": prompt}]}]})
        if r.status_code != 200:
            return None, f"Gemini API error {r.status_code}: {r.text[:300]}"
        data = r.json()
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip(), None
    except Exception as e:
        return None, f"Gemini request failed: {e}"


def classify_intent(message: str) -> tuple[str, str | None]:
    """Gemini first, rule-based fallback. Returns (intent, target_column_or_None).
    Target extraction is keyword-based and only used as a hint — the user
    confirms it before any training runs.
    """
    text, err = gemini_generate(
        "Classify this ML engineering request into exactly one word: analyze, preprocess, train, evaluate, explain, deploy, or chat.\n"
        f"Request: {message}\nAnswer with only the word."
    ) if gemini_available() else (None, "no key")
    if text:
        word = text.strip().lower().split()[0].strip(".,")
        if word in INTENTS:
            return word, _extract_target(message)
    return _rule_intent(message), _extract_target(message)


def _extract_target(message: str) -> str | None:
    low = message.lower()
    for kw in ["target", "predict"]:
        if kw in low:
            # crude: word after 'target' / 'predict'
            parts = low.replace("=", " ").replace(":", " ").split()
            for i, p in enumerate(parts):
                if p in ("target", "predict") and i + 1 < len(parts):
                    return parts[i + 1].strip(".,")
    return None


def _rule_intent(message: str) -> str:
    low = message.lower()
    if any(k in low for k in ["deploy", "docker", "api", "production"]):
        return "deploy"
    if any(k in low for k in ["explain", "shap", "why", "feature importance", "importance"]):
        return "explain"
    if any(k in low for k in ["evaluat", "compare", "best model", "metric", "confusion", "accuracy"]):
        return "evaluate"
    if any(k in low for k in ["train", "model banao", "fit"]):
        return "train"
    if any(k in low for k in ["preprocess", "clean", "missing", "scale", "encode", "impute"]):
        return "preprocess"
    if any(k in low for k in ["analy", "eda", "dataset", "profile", "data", "column"]):
        return "analyze"
    return "chat"
