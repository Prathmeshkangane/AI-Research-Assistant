import logging
import os
import threading
import time

import google.generativeai as genai

from config import Config

log = logging.getLogger(__name__)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
FALLBACK_MODEL_NAME = os.getenv("GEMINI_FALLBACK_MODEL", "")

TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "2"))
RETRY_BASE_DELAY = float(os.getenv("GEMINI_RETRY_BASE_DELAY", "0.5"))

# A model that hits quota is skipped for this long.
QUOTA_COOLDOWN_SECONDS = int(os.getenv("GEMINI_QUOTA_COOLDOWN_SECONDS", "300"))

# Output limit used when json_mode=True and no explicit limit is given.
JSON_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_JSON_MAX_OUTPUT_TOKENS", "8192"))

CIRCUIT_FAILURE_THRESHOLD = 5
CIRCUIT_RESET_SECONDS = 30

LLM_UNAVAILABLE = (
    "The AI service is temporarily unavailable. "
    "Please try again in a moment."
)

QUOTA_EXCEEDED = (
    "The daily free AI quota has been used up. Search still works; "
    "AI answers will be back after the quota resets."
)

FAILURE_MESSAGES = {
    LLM_UNAVAILABLE,
    QUOTA_EXCEEDED,
}

genai.configure(api_key=Config.GEMINI_API_KEY)

_primary_model = genai.GenerativeModel(MODEL_NAME)

_fallback_model = (
    genai.GenerativeModel(FALLBACK_MODEL_NAME)
    if FALLBACK_MODEL_NAME
    else None
)

# Circuit breaker state.
_circuit_lock = threading.Lock()
_failure_count = 0
_circuit_opened_at = None

# Per-model quota cooldown state.
_quota_lock = threading.Lock()
_quota_until = {}


def is_quota_error(exc):
    message = str(exc).lower()

    return any(
        term in message
        for term in (
            "429",
            "quota",
            "resourceexhausted",
            "resource_exhausted",
        )
    )


def _in_quota_cooldown(model_name):
    with _quota_lock:
        until = _quota_until.get(model_name)

        if until is None:
            return False

        if time.monotonic() >= until:
            del _quota_until[model_name]
            return False

        return True


def _mark_quota(model_name):
    with _quota_lock:
        _quota_until[model_name] = time.monotonic() + QUOTA_COOLDOWN_SECONDS

def reset_quota_cooldown():
    """Clear per-model quota cooldowns (used by tests)."""
    with _quota_lock:
        _quota_until.clear()


def circuit_is_open():
    global _circuit_opened_at

    with _circuit_lock:

        if _circuit_opened_at is None:
            return False

        elapsed = time.monotonic() - _circuit_opened_at

        if elapsed >= CIRCUIT_RESET_SECONDS:
            # Allow one request to test whether Gemini recovered.
            _circuit_opened_at = None
            return False

        return True


def record_success():
    global _failure_count, _circuit_opened_at

    with _circuit_lock:
        _failure_count = 0
        _circuit_opened_at = None


def record_failure():
    global _failure_count, _circuit_opened_at

    with _circuit_lock:

        _failure_count += 1

        if _failure_count >= CIRCUIT_FAILURE_THRESHOLD:
            _circuit_opened_at = time.monotonic()

            log.error(
                "Gemini circuit breaker opened",
                extra={
                    "stage": "circuit_breaker",
                    "model": MODEL_NAME,
                },
            )


def _generation_config(json_mode, max_output_tokens):
    kwargs = {}

    if json_mode:
        kwargs["response_mime_type"] = "application/json"

    if max_output_tokens:
        kwargs["max_output_tokens"] = int(max_output_tokens)
    elif json_mode:
        kwargs["max_output_tokens"] = JSON_MAX_OUTPUT_TOKENS

    return genai.GenerationConfig(**kwargs) if kwargs else None


def _call_model(model, prompt, model_name, json_mode=False, max_output_tokens=None):
    """Call one Gemini model with bounded retries."""

    config = _generation_config(json_mode, max_output_tokens)

    for attempt in range(MAX_RETRIES + 1):

        try:
            call_kwargs = {
                "request_options": {"timeout": TIMEOUT_SECONDS},
            }

            if config is not None:
                call_kwargs["generation_config"] = config

            response = model.generate_content(prompt, **call_kwargs)

            result = getattr(response, "text", None)

            if not result or not result.strip():
                raise ValueError("Gemini returned an empty response")

            return result.strip()

        except Exception as exc:

            if is_quota_error(exc):
                log.warning(
                    "Gemini quota exhausted",
                    extra={
                        "stage": "llm",
                        "model": model_name,
                    },
                )
                raise

            if attempt >= MAX_RETRIES:
                raise

            delay = RETRY_BASE_DELAY * (2 ** attempt)

            log.warning(
                "Gemini request failed; retrying",
                extra={
                    "stage": "llm_retry",
                    "model": model_name,
                },
            )

            time.sleep(delay)


def generate_text(prompt, json_mode=False, max_output_tokens=None):
    """
    Generate text using Gemini.

    Tries the primary model, then the fallback model. A model that hit
    quota is skipped for QUOTA_COOLDOWN_SECONDS so later calls do not
    waste a round trip on it.

    json_mode=True asks Gemini for a JSON-only reply (use it for any caller
    that parses the reply as JSON). max_output_tokens overrides the limit.

    Returns generated text or one of FAILURE_MESSAGES.
    """

    if circuit_is_open():

        log.warning(
            "Gemini request rejected by circuit breaker",
            extra={
                "stage": "circuit_breaker",
                "model": MODEL_NAME,
            },
        )

        return LLM_UNAVAILABLE

    candidates = [(_primary_model, MODEL_NAME)]

    if _fallback_model is not None and FALLBACK_MODEL_NAME != MODEL_NAME:
        candidates.append((_fallback_model, FALLBACK_MODEL_NAME))

    quota_hits = 0
    other_failures = 0

    for model, name in candidates:

        if _in_quota_cooldown(name):
            quota_hits += 1
            continue

        try:
            result = _call_model(
                model,
                prompt,
                name,
                json_mode=json_mode,
                max_output_tokens=max_output_tokens,
            )

            record_success()

            log.info(
                "Gemini generation succeeded",
                extra={
                    "stage": "llm" if name == MODEL_NAME else "llm_fallback",
                    "model": name,
                },
            )

            return result

        except Exception as exc:

            if is_quota_error(exc):
                _mark_quota(name)
                quota_hits += 1
                continue

            other_failures += 1

            log.exception(
                "Gemini model failed",
                extra={
                    "stage": "llm",
                    "model": name,
                },
            )

    # Every candidate failed or was skipped.
    if other_failures:
        record_failure()
        return LLM_UNAVAILABLE

    if quota_hits:
        return QUOTA_EXCEEDED

    return LLM_UNAVAILABLE