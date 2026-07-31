from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # API Keys
    openai_api_key: str = ""
    openai_base_url: str = ""
    anthropic_api_key: str = ""
    deepseek_api_key: str = ""
    doubao_api_key: str = ""
    doubao_base_url: str = "https://ark.cn-beijing.volces.com/api/v3"

    # Default LLM
    default_llm_provider: str = "openai"
    default_llm_model: str = "gpt-4o"

    # Storage Paths
    chroma_persist_dir: str = "./data/chroma"
    bm25_index_path: str = "./data/bm25/text_index.json"
    sqlite_db_path: str = "./research_rag.db"
    pdf_storage_dir: str = "./storage/papers"
    local_pdf_inbox_dir: str = "./storage/papers/inbox"
    image_storage_dir: str = "./storage/images"
    parser_audit_dir: str = "./storage/parser_audit"

    # Embedding Models
    embedding_model: str = "BAAI/bge-m3"
    bge_model_local_path: str = "./models/bge-m3/BAAI/bge-m3"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_local_path: str = "./models/bge-reranker-v2-m3"
    reranker_max_length: int = 512
    reranker_batch_size: int = 16

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
