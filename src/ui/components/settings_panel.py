import streamlit as st

from src.config.llm_registry import LLMProvider, PROVIDER_MODELS
from src.generation.llm_factory import supports_vision


def render_settings_panel() -> dict:
    with st.sidebar.expander("LLM Settings", expanded=True):
        provider = st.selectbox(
            "Provider",
            options=[p.value for p in LLMProvider],
            index=0,
            key="settings_provider",
        )

        models = PROVIDER_MODELS.get(LLMProvider(provider), [])
        model = st.selectbox(
            "Model",
            options=models,
            index=0,
            key="settings_model",
        )

        mode_options = ["Text Only"]
        if supports_vision(provider, model):
            mode_options.append("Multimodal")

        retrieval_mode = st.radio(
            "Retrieval Mode",
            options=mode_options,
            index=0,
            horizontal=True,
            key="settings_mode",
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            key="settings_temperature",
        )

    return {
        "provider": provider,
        "model": model,
        "retrieval_mode": "multimodal" if retrieval_mode == "Multimodal" else "text_only",
        "temperature": temperature,
    }
