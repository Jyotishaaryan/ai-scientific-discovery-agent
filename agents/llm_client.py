"""Thin wrapper around the official Groq SDK.

Purpose: one place that reads GROQ_API_KEY / GROQ_MODEL from the environment, calls the
model, and turns every failure (missing key, invalid model, API error, bad JSON) into a
clear LLMError. No key or model is ever hardcoded.
"""
import json
import re

import config


class LLMError(RuntimeError):
    """Raised when the LLM cannot be used or returns unusable output."""


def llm_status() -> dict:
    key, model = config.groq_api_key(), config.groq_model()
    return {"has_key": bool(key), "has_model": bool(model), "ready": bool(key and model), "model": model or None}


def _client():
    key, model = config.groq_api_key(), config.groq_model()
    if not key:
        raise LLMError("GROQ_API_KEY is not set. Add it to your .env file (see .env.example).")
    if not model:
        raise LLMError("GROQ_MODEL is not set. Choose a model available to your Groq account and set it in .env.")
    try:
        from groq import Groq
    except ImportError as exc:  # pragma: no cover
        raise LLMError("The 'groq' package is not installed. Run: pip install groq") from exc
    return Groq(api_key=key), model


def extract_json(text: str) -> dict:
    """Parse a JSON object from model output (tolerates code fences and surrounding prose)."""
    if not text:
        raise LLMError("Model returned empty output.")
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("Model output did not contain a JSON object.")
        try:
            obj = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model output was not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise LLMError("Model output JSON was not an object.")
    return obj


def chat(system: str, user: str, temperature: float = 0.1, json_mode: bool = False, max_tokens: int = 2500) -> str:
    client, model = _client()
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:  # SDK raises several subclasses; map them to readable messages
        name = type(exc).__name__
        msg = str(exc)
        low = msg.lower()
        if "model" in low and ("not found" in low or "does not exist" in low or "decommission" in low or "invalid" in low):
            raise LLMError(f"Groq rejected the model '{model}' (not available to your account). Update GROQ_MODEL. Details: {msg}") from exc
        if "401" in msg or "invalid api key" in low or name == "AuthenticationError":
            raise LLMError("Groq rejected the API key (authentication failed). Check GROQ_API_KEY.") from exc
        if "429" in msg or name == "RateLimitError":
            raise LLMError("Groq rate limit reached. Wait a moment and try again.") from exc
        raise LLMError(f"Groq API call failed ({name}): {msg}") from exc
    try:
        return resp.choices[0].message.content or ""
    except (AttributeError, IndexError) as exc:
        raise LLMError("Unexpected response shape from Groq.") from exc


def chat_json(system: str, user: str, temperature: float = 0.1, max_tokens: int = 2500) -> dict:
    """Ask for a JSON object; retry once without json_mode if the model does not support it."""
    try:
        return extract_json(chat(system, user, temperature, json_mode=True, max_tokens=max_tokens))
    except LLMError as first:
        if "rejected the model" in str(first) or "API key" in str(first) or "not set" in str(first):
            raise
        return extract_json(chat(system, user, temperature, json_mode=False, max_tokens=max_tokens))
