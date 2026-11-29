"""Provider Configuration, Validation, and Model Management for NoteBot."""

import os
import hashlib
from typing import Optional, List, Tuple, Any
from notebot.config.settings import (
    PROVIDER_GOOGLE,
    PROVIDER_OPENAI,
    PROVIDER_GROQ,
    PROVIDER_OPENROUTER,
    DEFAULT_LLM_MODELS,
    get_provider_api_key
)
from notebot.config.logging_config import setup_logger

logger = setup_logger("notebot.provider_manager")

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    HAS_GOOGLE = True
except ImportError:
    HAS_GOOGLE = False

try:
    from langchain_openai import ChatOpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from langchain_groq import ChatGroq
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False


def validate_provider_key(provider: str, key: Optional[str]) -> Tuple[bool, Optional[str]]:
    """
    Validates that the provided key format matches the expected provider.
    Returns (is_valid, error_reason).
    """
    if not key or not key.strip():
        return False, f"API Key for {provider.title()} is missing or empty."

    k = key.strip()
    prov = provider.lower()

    if prov == PROVIDER_GOOGLE:
        if not (k.startswith("AIza") or k.startswith("AQ.") or "." in k or len(k) >= 30):
            return False, "Key format appears invalid for Google Gemini (expected prefix 'AIza...')."
    elif prov == PROVIDER_OPENAI:
        if not (k.startswith("sk-") or k.startswith("sk-proj-")):
            return False, "Key format appears invalid for OpenAI (expected prefix 'sk-...')."
    elif prov == PROVIDER_GROQ:
        if not k.startswith("gsk_"):
            return False, "Key format appears invalid for Groq (expected prefix 'gsk_...')."
    elif prov == PROVIDER_OPENROUTER:
        if not k.startswith("sk-or-"):
            return False, "Key format appears invalid for OpenRouter (expected prefix 'sk-or-...')."

    return True, None


# In-memory thread-safe client cache to avoid recreating HTTP sessions & TLS handshakes per turn
_LLM_CLIENT_CACHE = {}
_DISCOVERED_GEMINI_MODELS = {}


_EXCLUDED_GEMINI_MODEL_TOKENS = (
    "embedding",
    "-tts",
    "-image",
    "image-generation",
    "native-audio",
    "-audio",
    "robotics",
    "computer-use",
    "deep-research",
    "customtools",
    "aqa",
    "imagen",
    "veo",
)


def _is_chat_capable_gemini_model(clean_name: str, actions: List[str]) -> bool:
    """Returns True if the model name and supported actions represent a text-chat Gemini model."""
    lower = clean_name.lower()
    if not lower.startswith("gemini-"):
        return False
    if any(tok in lower for tok in _EXCLUDED_GEMINI_MODEL_TOKENS):
        return False
    if actions:
        return any("generateContent" in a or "generate_content" in a for a in actions)
    return True


def get_available_gemini_models(api_key: Optional[str] = None) -> List[str]:
    """Dynamically queries the Google Gemini API to discover supported models for this specific API key.
    Caches results per API key hash. If discovery fails or key is missing, falls back to the robust static hierarchy.
    """
    if not api_key or not api_key.strip():
        return DEFAULT_LLM_MODELS[PROVIDER_GOOGLE]

    k = api_key.strip()
    key_hash = hashlib.sha256(k.encode("utf-8")).hexdigest()
    if key_hash in _DISCOVERED_GEMINI_MODELS:
        return _DISCOVERED_GEMINI_MODELS[key_hash]

    discovered = []
    fallback_candidates = []
    try:
        from google.genai.client import Client
        client = Client(api_key=k)
        for m in client.models.list():
            name = m.name or ""
            clean_name = name.replace("models/", "").strip()
            if not clean_name:
                continue
            actions = getattr(m, "supported_actions", []) or []

            if _is_chat_capable_gemini_model(clean_name, actions):
                if clean_name not in discovered:
                    discovered.append(clean_name)
            elif "gemini" in clean_name.lower() and "embedding" not in clean_name.lower():
                supports_gen = any("generateContent" in a or "generate_content" in a for a in actions) if actions else True
                if supports_gen and clean_name not in fallback_candidates:
                    fallback_candidates.append(clean_name)
    except Exception as e:
        logger.warning(f"Dynamic Gemini model discovery encountered ({e}); using static hierarchy.")

    candidates = discovered or fallback_candidates
    if candidates:
        # Sort priority: stable flash models first, then newer/other flash, then pro models
        def model_priority(name: str):
            n = name.lower()
            if n == "gemini-2.5-flash":
                return (0, n)
            if n == "gemini-2.5-flash-lite":
                return (1, n)
            if "2.5-flash" in n and "preview" not in n and "exp" not in n:
                return (2, n)
            if n == "gemini-2.0-flash":
                return (3, n)
            if n == "gemini-2.0-flash-lite":
                return (4, n)
            if "2.0-flash" in n and "preview" not in n and "exp" not in n:
                return (5, n)
            if n == "gemini-flash-latest":
                return (6, n)
            if "flash" in n and "preview" not in n and "exp" not in n:
                return (7, n)
            if "flash" in n:
                return (8, n)
            if n == "gemini-2.5-pro":
                return (9, n)
            if "pro" in n and "preview" not in n and "exp" not in n:
                return (10, n)
            if "pro" in n:
                return (11, n)
            return (20, n)

        candidates.sort(key=model_priority)
        _DISCOVERED_GEMINI_MODELS[key_hash] = candidates
        logger.info(f"Dynamically discovered {len(candidates)} active Gemini models for API key.")
        return candidates

    return DEFAULT_LLM_MODELS[PROVIDER_GOOGLE]


def get_llm_instance(
    provider: str,
    model_name: str,
    key: str,
    temperature: float = 0.3,
    max_tokens: int = 2048,
    streaming: bool = True
) -> Any:
    """
    Instantiates an LLM instance for inference with bounded timeouts and retries.
    Caches client instances per (provider, model, key_hash) to avoid TLS handshake overhead.
    """
    key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest() if key else "no_key"
    cache_key = (provider.lower(), model_name, key_hash, float(temperature), int(max_tokens), bool(streaming))
    if cache_key in _LLM_CLIENT_CACHE:
        return _LLM_CLIENT_CACHE[cache_key]

    prov = provider.lower()

    if prov == PROVIDER_GOOGLE:
        if not HAS_GOOGLE:
            raise ImportError("Package 'langchain-google-genai' is required for Google Gemini.")
        client = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=key,
            temperature=temperature,
            max_output_tokens=max_tokens,
            streaming=streaming,
            timeout=30.0,
            max_retries=1
        )

    elif prov == PROVIDER_GROQ:
        if not HAS_GROQ:
            raise ImportError("Package 'langchain-groq' is required for Groq models.")
        client = ChatGroq(
            model=model_name,
            groq_api_key=key,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=streaming,
            timeout=30.0,
            max_retries=2
        )

    elif prov == PROVIDER_OPENROUTER:
        if not HAS_OPENAI:
            raise ImportError("Package 'langchain-openai' is required for OpenRouter.")
        client = ChatOpenAI(
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=streaming,
            timeout=30.0,
            max_retries=2
        )

    elif prov == PROVIDER_OPENAI:
        if not HAS_OPENAI:
            raise ImportError("Package 'langchain-openai' is required for OpenAI models.")
        client = ChatOpenAI(
            api_key=key,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=streaming,
            timeout=30.0,
            max_retries=2
        )

    else:
        raise ValueError(f"Unsupported provider: '{provider}'")

    _LLM_CLIENT_CACHE[cache_key] = client
    return client


def classify_api_error(error: Exception) -> str:
    """
    Translates raw exception messages into user-friendly, actionable diagnostic guidance.
    """
    err_str = str(error).lower()
    
    if "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str:
        return "❌ **API Quota Exceeded (429)**: Your rate limit or free tier credits for this provider have been exhausted. Please check your provider account limits or switch to an alternate provider in the sidebar."
    
    if "401" in err_str or "invalid_api_key" in err_str or "api_key_invalid" in err_str or "authentication" in err_str:
        return "❌ **Invalid API Key (401)**: The provided key was rejected by the provider. Please verify your API key in the sidebar."
    
    if "404" in err_str or "not_found" in err_str:
        return f"❌ **Model Unavailable (404)**: The requested model could not be accessed. Details: {error}"
    
    if "connection" in err_str or "getaddrinfo" in err_str or "timed out" in err_str:
        return "❌ **Network Connection Error**: Unable to reach the provider servers. Please verify your internet connection."

    return f"❌ **Inference Error**: {str(error)}"

