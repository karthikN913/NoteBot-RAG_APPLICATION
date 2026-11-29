"""Unit Tests for Provider Validation, Key Mapping, and Error Handling."""

import os
import pytest
from notebot.config.settings import (
    PROVIDER_GOOGLE,
    PROVIDER_OPENAI,
    PROVIDER_GROQ,
    PROVIDER_OPENROUTER,
    get_provider_api_key
)
from notebot.llm.provider_manager import (
    validate_provider_key,
    classify_api_error
)


def test_provider_key_mapping(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestGeminiKey123456789012345")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-TestOpenAIKey123456789012345")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_TestGroqKey123456789012345")

    # Strictly fetches designated key for Google, ignoring OpenAI or Groq
    assert get_provider_api_key(PROVIDER_GOOGLE) == "AIzaSyTestGeminiKey123456789012345"
    assert get_provider_api_key(PROVIDER_OPENAI) == "sk-proj-TestOpenAIKey123456789012345"
    assert get_provider_api_key(PROVIDER_GROQ) == "gsk_TestGroqKey123456789012345"

    # User runtime override takes priority
    assert get_provider_api_key(PROVIDER_GOOGLE, user_override_key="custom_runtime_key") == "custom_runtime_key"


def test_validate_provider_key():
    # Valid formats
    assert validate_provider_key(PROVIDER_GOOGLE, "AIzaSyTest1234567890123456789012345")[0] is True
    assert validate_provider_key(PROVIDER_OPENAI, "sk-proj-1234567890123456789012345678")[0] is True
    assert validate_provider_key(PROVIDER_GROQ, "gsk_1234567890123456789012345678")[0] is True
    assert validate_provider_key(PROVIDER_OPENROUTER, "sk-or-1234567890123456789012345678")[0] is True

    # Empty
    assert validate_provider_key(PROVIDER_GOOGLE, "")[0] is False

    # Mismatched formats
    assert validate_provider_key(PROVIDER_GROQ, "AIzaSyGoogleKey")[0] is False
    assert validate_provider_key(PROVIDER_OPENAI, "gsk_GroqKey")[0] is False


def test_classify_api_error():
    # 429 Rate limit
    msg = classify_api_error(Exception("429 RESOURCE_EXHAUSTED: Quota exceeded for project"))
    assert "429" in msg or "quota" in msg.lower()

    # 401 Invalid key
    msg = classify_api_error(Exception("401 Unauthorized: Invalid API key provided"))
    assert "401" in msg or "invalid" in msg.lower()

    # 404 Model not found
    msg = classify_api_error(Exception("404 NOT_FOUND: models/gemini-1.5-pro is not found"))
    assert "404" in msg or "model" in msg.lower()


def test_get_available_gemini_models():
    from notebot.llm.provider_manager import get_available_gemini_models
    from notebot.config.settings import DEFAULT_LLM_MODELS
    # Without key, returns static hierarchy with no retired 1.5 models
    models = get_available_gemini_models()
    assert len(models) >= 3
    assert any("flash" in m for m in models)
    assert not any("1.5" in m for m in DEFAULT_LLM_MODELS[PROVIDER_GOOGLE])


def test_get_available_gemini_models_filters_non_chat_models(monkeypatch):
    """Ensures dynamic discovery filters out TTS, image, embedding, and robotics models
    and prioritizes stable chat models like gemini-2.5-flash first.
    """
    from types import SimpleNamespace
    import notebot.llm.provider_manager as pm

    pm._DISCOVERED_GEMINI_MODELS.clear()

    fake_models = [
        SimpleNamespace(name="models/gemini-2.5-flash-preview-tts", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-flash-image", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-embedding-001", supported_actions=["embedContent"]),
        SimpleNamespace(name="models/gemini-2.0-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-pro", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
    ]

    class FakeClient:
        def __init__(self, api_key):
            self.models = SimpleNamespace(list=lambda: fake_models)

    monkeypatch.setattr("google.genai.client.Client", FakeClient)

    models = pm.get_available_gemini_models("AIzaSyFakeDiscoveryKey1234567890")
    assert models[0] == "gemini-2.5-flash"
    assert "gemini-2.0-flash" in models
    assert "gemini-2.5-pro" in models
    assert "gemini-2.5-flash-preview-tts" not in models
    assert "gemini-2.5-flash-image" not in models
    assert "gemini-embedding-001" not in models


def test_stream_rag_response_resilient_fallback_on_404(monkeypatch):
    """Verifies that if the preferred model throws a 404 NOT_FOUND,
    stream_rag_response automatically tries discovered and hierarchy models.
    """
    from notebot.llm.response_generator import stream_rag_response
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    attempted_models = []

    def mock_get_llm_instance(provider, model_name, key, **kwargs):
        attempted_models.append(model_name)
        if model_name == "gemini-1.5-flash":
            def failing_func(prompt_val):
                raise Exception("404 NOT_FOUND: models/gemini-1.5-flash is not found")
            return RunnableLambda(failing_func)
        else:
            def working_func(prompt_val):
                yield AIMessage(content="Grounded pedagogical explanation")
            return RunnableLambda(working_func)

    monkeypatch.setattr("notebot.llm.response_generator.get_llm_instance", mock_get_llm_instance)
    monkeypatch.setattr(
        "notebot.llm.response_generator.get_available_gemini_models",
        lambda key: ["gemini-3.0-flash-discovered", "gemini-2.5-flash"]
    )

    sample_doc = Document(page_content="Photosynthesis converts light into chemical energy.", metadata={"source": "bio.pdf", "page": 1})
    generator = stream_rag_response(
        provider=PROVIDER_GOOGLE,
        api_key="AIzaSyFakeKey12345",
        query="What is photosynthesis?",
        documents=[sample_doc],
        chat_history=[],
        model_override="gemini-1.5-flash"
    )

    tokens = list(generator)
    assert len(tokens) > 0
    assert "Grounded" in tokens[0]
    # Verify gemini-1.5-flash was attempted first, failed with 404, and automatically fell back to discovered model
    assert attempted_models[0] == "gemini-1.5-flash"
    assert attempted_models[1] == "gemini-3.0-flash-discovered"


def test_stream_rag_response_fails_fast_on_401(monkeypatch):
    """Verifies that invalid API key (401) fails immediately without retrying every model."""
    from notebot.llm.response_generator import stream_rag_response
    from langchain_core.documents import Document
    from langchain_core.runnables import RunnableLambda

    attempted_models = []

    def mock_get_llm_instance(provider, model_name, key, **kwargs):
        attempted_models.append(model_name)
        def failing_func(prompt_val):
            raise Exception("401 Unauthorized: API_KEY_INVALID")
        return RunnableLambda(failing_func)

    monkeypatch.setattr("notebot.llm.response_generator.get_llm_instance", mock_get_llm_instance)
    monkeypatch.setattr(
        "notebot.llm.response_generator.get_available_gemini_models",
        lambda key: ["gemini-2.5-flash", "gemini-2.0-flash"]
    )

    sample_doc = Document(page_content="Sample context.", metadata={"source": "doc.pdf", "page": 1})
    with pytest.raises(Exception, match="401"):
        list(stream_rag_response(
            provider=PROVIDER_GOOGLE,
            api_key="AIzaSyInvalidKey",
            query="Test?",
            documents=[sample_doc],
            chat_history=[],
            model_override="gemini-2.5-flash"
        ))

    assert len(attempted_models) == 1


