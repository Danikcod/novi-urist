import os
from dataclasses import dataclass


@dataclass
class Settings:
    bot_token: str = os.getenv("BOT_TOKEN", "")
    data_dir: str = os.getenv("DATA_DIR", "data")
    vector_db_dir: str = os.getenv("VECTOR_DB_DIR", "vector_db")
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.55"))
    allowed_sources: tuple[str, ...] = tuple(
        source.strip() for source in os.getenv("ALLOWED_SOURCES", "").split(",") if source.strip()
    )


settings = Settings()
