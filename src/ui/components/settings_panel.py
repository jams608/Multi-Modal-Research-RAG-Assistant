import streamlit as st

from src.config.llm_registry import LLMProvider, PROVIDER_MODELS
from src.generation.llm_factory import supports_vision


_CUSTOM_MODEL_OPTION = "Custom model..."
_SESSION_SETTING_PREFIXES = (
    "settings_provider",
    "settings_model_",
    "settings_custom_model_",
    "settings_api_key_",
    "settings_mode",
    "settings_temperature",
    "settings_use_reranker",
    "settings_reranker_candidates",
)


def _clear_session_settings() -> None:
    """Remove credentials and model preferences from this Streamlit session."""
    for key in list(st.session_state):
        if key.startswith(_SESSION_SETTING_PREFIXES):
            del st.session_state[key]


def render_settings_panel() -> dict:
    with st.sidebar.expander("LLM Settings", expanded=True):
        provider = st.selectbox(
            "Provider",
            options=[p.value for p in LLMProvider],
            index=0,
            key="settings_provider",
        )

        models = PROVIDER_MODELS.get(LLMProvider(provider), [])
        model_choice = st.selectbox(
            "Model",
            options=[*models, _CUSTOM_MODEL_OPTION],
            index=0,
            key=f"settings_model_{provider}",
        )
        if model_choice == _CUSTOM_MODEL_OPTION:
            model = st.text_input(
                "Custom model ID",
                placeholder="Enter the exact model ID",
                key=f"settings_custom_model_{provider}",
            ).strip()
        else:
            model = model_choice

        api_key = st.text_input(
            "API Key",
            type="password",
            placeholder=f"Enter your {provider} API key",
            key=f"settings_api_key_{provider}",
            help="Kept only in this Streamlit session and never written to disk.",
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

        st.caption(
            "The API key and model selection stay in memory only. "
            "Stop the UI service with Ctrl+C to release them immediately."
        )
        if st.button(
            "Clear session credentials",
            use_container_width=True,
            key="clear_session_credentials",
        ):
            _clear_session_settings()
            st.rerun()

    with st.sidebar.expander("Retrieval Settings", expanded=True):
        use_reranker = st.checkbox(
            "Use Reranker",
            value=True,
            key="settings_use_reranker",
            help=(
                "Retrieve a larger candidate set with BGE-M3, then use a "
                "CrossEncoder to select the most relevant passages."
            ),
        )
        reranker_candidate_k = st.slider(
            "Candidates before reranking",
            min_value=5,
            max_value=50,
            value=30,
            step=5,
            disabled=not use_reranker,
            key="settings_reranker_candidates",
        )
        st.caption(
            "Default flow: vector retrieval Top 30 → Reranker Top 5. "
            "The first use may need to download and load the reranker model."
        )

    return {
        "provider": provider,
        "model": model,
        "api_key": api_key,
        "retrieval_mode": "multimodal" if retrieval_mode == "Multimodal" else "text_only",
        "temperature": temperature,
        "use_reranker": use_reranker,
        "reranker_candidate_k": reranker_candidate_k,
    }
