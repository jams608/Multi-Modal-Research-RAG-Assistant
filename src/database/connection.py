from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, Session

from src.config.settings import settings

engine = create_engine(
    f"sqlite:///{settings.sqlite_db_path}",
    echo=False,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_session() -> Session:
    return SessionLocal()


def init_db() -> None:
    from src.database.models import Base

    Base.metadata.create_all(bind=engine)
    _migrate_conversation_memory_fields()


def _migrate_conversation_memory_fields() -> None:
    if engine.dialect.name != "sqlite":
        return

    existing_columns = {
        column["name"] for column in inspect(engine).get_columns("conversations")
    }
    missing_columns = {
        "memory_summary": "TEXT",
        "memory_summary_through_message_id": "INTEGER",
    }

    with engine.begin() as db_connection:
        for column_name, column_type in missing_columns.items():
            if column_name not in existing_columns:
                db_connection.execute(
                    text(
                        f"ALTER TABLE conversations ADD COLUMN {column_name} {column_type}"
                    )
                )
