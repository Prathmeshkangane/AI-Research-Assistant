
import logging
import os
import threading
import time

import google.generativeai as genai

from config import Config

log = logging.getLogger(__name__)

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

FALLBACK_MODEL_NAME = os.getenv(
    "GEMINI_FALLBACK_MODEL",
    ""
)

TIMEOUT_SECONDS = int(
    os.getenv("GEMINI_TIMEOUT_SECONDS", "30")
)

MAX_RETRIES = int(
    os.getenv("GEMINI_MAX_RETRIES", "2")
)

RETRY_BASE_DELAY = float(
    os.getenv("GEMINI_RETRY_BASE_DELAY", "0.5")
)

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


def _call_model(model, prompt, model_name):
    """Call one Gemini model with bounded retries."""

    for attempt in range(MAX_RETRIES + 1):

        try:
            response = model.generate_content(
                prompt,
                request_options={
                    "timeout": TIMEOUT_SECONDS
                },
            )

            result = getattr(response, "text", None)

            if not result or not result.strip():
                raise ValueError(
                    "Gemini returned an empty response"
                )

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


def generate_text(prompt):
    """
    Generate text using Gemini.

    Returns either generated text or one of FAILURE_MESSAGES.
    Existing services can continue using this function unchanged.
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

    try:

        result = _call_model(
            _primary_model,
            prompt,
            MODEL_NAME,
        )

        record_success()

        log.info(
            "Gemini generation succeeded",
            extra={
                "stage": "llm",
                "model": MODEL_NAME,
            },
        )

        return result

    except Exception as primary_error:

        if is_quota_error(primary_error):
            return QUOTA_EXCEEDED

        log.exception(
            "Primary Gemini model failed",
            extra={
                "stage": "llm",
                "model": MODEL_NAME,
            },
        )

        # Try the configured fallback model if available.
        if _fallback_model is not None:

            try:

                result = _call_model(
                    _fallback_model,
                    prompt,
                    FALLBACK_MODEL_NAME,
                )

                record_success()

                log.info(
                    "Fallback Gemini model succeeded",
                    extra={
                        "stage": "llm_fallback",
                        "model": FALLBACK_MODEL_NAME,
                    },
                )

                return result

            except Exception as fallback_error:

                if is_quota_error(fallback_error):
                    log.warning(
                        "Fallback Gemini quota exhausted"
                    )

                else:
                    log.exception(
                        "Fallback Gemini model failed",
                        extra={
                            "stage": "llm_fallback",
                            "model": FALLBACK_MODEL_NAME,
                        },
                    )

        record_failure()

        return LLM_UNAVAILABLE
