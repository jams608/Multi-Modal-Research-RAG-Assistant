from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel

from src.config.settings import settings

_SUPPORTED_VISION_MODELS = {
    "gpt-4o", "gpt-4o-mini", "gpt-4-turbo",
    "claude-sonnet-4-20250514", "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022", "claude-3-opus-20240229",
    "doubao-seed-2-0-pro-260215",
}


def create_llm(
    provider: str,
    model: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    api_key: str | None = None,
) -> BaseChatModel:
    if provider == "openai":
        return ChatOpenAI(
            model=model or "gpt-4o",
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=settings.openai_api_key if api_key is None else api_key,
            base_url=settings.openai_base_url or None,
        )
    elif provider == "claude":
        return ChatAnthropic(
            model=model or "claude-sonnet-4-20250514",
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=settings.anthropic_api_key if api_key is None else api_key,
        )
    elif provider == "deepseek":
        return ChatOpenAI(
            model=model or "deepseek-chat",
            temperature=temperature,
            max_tokens=max_tokens,
            base_url="https://api.deepseek.com/v1",
            api_key=settings.deepseek_api_key if api_key is None else api_key,
        )
    elif provider == "doubao":
        return ChatOpenAI(
            model=model or "doubao-seed-2-0-pro-260215",
            temperature=temperature,
            max_tokens=max_tokens,
            base_url=settings.doubao_base_url,
            api_key=settings.doubao_api_key if api_key is None else api_key,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")


def supports_vision(provider: str, model: str) -> bool:
    if provider == "deepseek":
        return False
    return model in _SUPPORTED_VISION_MODELS
