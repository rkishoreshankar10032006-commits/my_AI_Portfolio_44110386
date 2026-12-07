"""Groq API client, prompt loader, and grounded AI response generators."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import APIConnectionError, APIError, AuthenticationError, Groq, RateLimitError

load_dotenv()

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


class GroqConfigError(RuntimeError):
    """Raised when GROQ_API_KEY is missing or invalid."""


class GroqRequestError(RuntimeError):
    """Raised when the Groq API fails due to network, rate limit, or server error."""


class GroqOutputError(RuntimeError):
    """Raised when the LLM returns empty or invalid structured output."""


def get_secret_or_env(key: str, default: str | None = None) -> str | None:
    """Read configuration from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass

    env_val = os.getenv(key)
    if env_val and env_val.strip():
        return env_val.strip()
    return default


def get_groq_model() -> str:
    """Return configured Groq model name."""
    return get_secret_or_env("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL


def has_configured_api_key() -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is available in st.secrets or .env."""
    api_key = get_secret_or_env("GROQ_API_KEY")
    return bool(api_key and api_key != "your_groq_api_key_here")


def get_groq_client(api_key_override: str | None = None) -> Groq:
    """Create a Groq client using st.secrets, .env, or an explicit session key override."""
    api_key = (api_key_override or "").strip() or get_secret_or_env("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        raise GroqConfigError(
            "GROQ_API_KEY is not configured. Add it to .env locally, Streamlit App Secrets, "
            "or enter it in the sidebar for this session."
        )
    return Groq(api_key=api_key)


def load_prompt(filename: str) -> str:
    """Load a prompt template from the prompts/ directory."""
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def _call_groq_chat(
    prompt: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 500,
    client: Groq | None = None,
    model: str | None = None,
) -> str:
    """Execute a chat completion against the Groq API with explicit error handling."""
    groq_client = client or get_groq_client()
    chosen_model = model or get_groq_model()

    kwargs: dict[str, Any] = {
        "model": chosen_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        response = groq_client.chat.completions.create(**kwargs)
    except AuthenticationError as exc:
        raise GroqConfigError(
            "Groq API authentication failed. Please check your GROQ_API_KEY."
        ) from exc
    except RateLimitError as exc:
        raise GroqRequestError(
            "Groq API rate limit reached. Please wait a moment and try again."
        ) from exc
    except APIConnectionError as exc:
        raise GroqRequestError(
            "Could not connect to the Groq API. Please check your internet connection."
        ) from exc
    except APIError as exc:
        raise GroqRequestError(f"Groq API error: {exc}") from exc

    choices = getattr(response, "choices", None) or []
    if not choices or not getattr(choices[0].message, "content", None):
        raise GroqOutputError("Groq API returned an empty response.")
    return choices[0].message.content.strip()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, stripping code fences if present."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GroqOutputError(
            f"AI returned invalid filter JSON: {exc}. Raw output: {raw_text[:200]}"
        ) from exc

    if not isinstance(parsed, dict):
        raise GroqOutputError("AI filter output was not a JSON object.")
    return parsed


def _ensure_data_label(text: str) -> str:
    """Ensure the Critical AI Rule label is present on AI-generated outputs."""
    label = "Data as per uploaded file."
    if "data as per uploaded file" not in text.lower():
        return f"{text.rstrip()}\n\n{label}"
    return text


def enforce_word_limit(text: str, max_words: int = 150) -> str:
    """Ensure match-preview note stays within max_words while preserving the CSV label."""
    labeled = _ensure_data_label(text)
    words = labeled.split()
    if len(words) <= max_words:
        return labeled

    label = "Data as per uploaded file."
    body = re.sub(r"Data as per uploaded file\.?", "", labeled, flags=re.IGNORECASE).strip()
    label_words = label.split()
    budget = max(1, max_words - len(label_words))
    trimmed_body = " ".join(body.split()[:budget]).rstrip(" ,;:-")
    if trimmed_body and trimmed_body[-1] not in ".!?":
        trimmed_body += "."
    return f"{trimmed_body}\n\n{label}"


def generate_filter_json(
    question: str,
    available_teams: list[str],
    *,
    prompt_file: str = "filter_json.txt",
    client: Groq | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Convert a plain-English user question into a structured pandas filter JSON."""
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    template = load_prompt(prompt_file)
    prompt = template.format(
        teams=", ".join(sorted(available_teams)),
        question=question.strip(),
    )
    raw = _call_groq_chat(
        prompt,
        json_mode=True,
        temperature=0.0,
        max_tokens=350,
        client=client,
        model=model,
    )
    return _extract_json_object(raw)


def generate_qa_answer(
    question: str,
    filter_spec: dict[str, Any],
    pandas_summary: dict[str, Any],
    filtered_rows_records: list[dict[str, Any]],
    *,
    client: Groq | None = None,
    model: str | None = None,
) -> str:
    """Generate a concise stat-backed answer strictly from filtered CSV rows."""
    template = load_prompt("qa_answer.txt")
    prompt = template.format(
        question=question.strip(),
        filter_json=json.dumps(filter_spec, indent=2),
        pandas_summary=json.dumps(pandas_summary, indent=2),
        filtered_rows=json.dumps(filtered_rows_records, indent=2),
    )
    raw = _call_groq_chat(
        prompt,
        json_mode=False,
        temperature=0.1,
        max_tokens=350,
        client=client,
        model=model,
    )
    return _ensure_data_label(raw)


def generate_player_comparison(
    player_a: str,
    player_b: str,
    format_scope: str,
    comparison_summary: dict[str, Any],
    player_rows_records: list[dict[str, Any]],
    *,
    client: Groq | None = None,
    model: str | None = None,
) -> str:
    """Generate a statistical comparison between two selected players from CSV rows only."""
    template = load_prompt("player_comparison.txt")
    prompt = template.format(
        player_a=player_a,
        player_b=player_b,
        format_scope=format_scope,
        comparison_summary=json.dumps(comparison_summary, indent=2),
        player_rows=json.dumps(player_rows_records, indent=2),
    )
    raw = _call_groq_chat(
        prompt,
        json_mode=False,
        temperature=0.1,
        max_tokens=450,
        client=client,
        model=model,
    )
    return _ensure_data_label(raw)


def generate_match_preview(
    team_a: str,
    team_b: str,
    format_scope: str,
    team_summary: dict[str, Any],
    *,
    client: Groq | None = None,
    model: str | None = None,
) -> str:
    """Generate a match-preview note (<= 150 words) strictly from pandas team summaries."""
    template = load_prompt("match_preview.txt")
    prompt = template.format(
        team_a=team_a,
        team_b=team_b,
        format_scope=format_scope,
        team_summary=json.dumps(team_summary, indent=2),
    )
    raw = _call_groq_chat(
        prompt,
        json_mode=False,
        temperature=0.2,
        max_tokens=260,
        client=client,
        model=model,
    )
    return enforce_word_limit(raw, max_words=150)
