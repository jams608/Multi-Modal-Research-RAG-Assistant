from enum import StrEnum


class LLMProvider(StrEnum):
    OPENAI = "openai"
    CLAUDE = "claude"
    DEEPSEEK = "deepseek"
    DOUBAO = "doubao"


PROVIDER_MODELS: dict[LLMProvider, list[str]] = {
    LLMProvider.OPENAI: [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4-turbo",
        "gpt-3.5-turbo",
    ],
    LLMProvider.CLAUDE: [
        "claude-sonnet-4-20250514",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "claude-3-opus-20240229",
    ],
    LLMProvider.DEEPSEEK: [
        "deepseek-chat",
        "deepseek-reasoner",
    ],
    LLMProvider.DOUBAO: [
        "doubao-seed-2-0-pro-260215",
        "doubao-seed-2-0-lite-260215",
    ],
}
