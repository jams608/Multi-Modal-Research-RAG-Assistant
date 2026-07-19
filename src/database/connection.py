from datetime import datetime, timezone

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
    from src.database.models import Base, DEFAULT_LIBRARY_ID, DEFAULT_LIBRARY_NAME

    Base.metadata.create_all(bind=engine)
    _migrate_library_schema(DEFAULT_LIBRARY_ID, DEFAULT_LIBRARY_NAME)


def _migrate_library_schema(default_library_id: str, default_library_name: str) -> None:
    """Add library columns to databases created by older project versions."""
    with engine.begin() as connection:
        inspector = inspect(connection)
        paper_columns = {column["name"] for column in inspector.get_columns("papers")}
        conversation_columns = {
            column["name"] for column in inspector.get_columns("conversations")
        }

        if "library_id" not in paper_columns:
            connection.execute(text("ALTER TABLE papers ADD COLUMN library_id VARCHAR(36)"))
        if "library_id" not in conversation_columns:
            connection.execute(
                text("ALTER TABLE conversations ADD COLUMN library_id VARCHAR(36)")
            )

        connection.execute(
            text(
                "INSERT OR IGNORE INTO libraries (id, name, created_date) "
                "VALUES (:id, :name, :created_date)"
            ),
            {
                "id": default_library_id,
                "name": default_library_name,
                "created_date": datetime.now(timezone.utc),
            },
        )
        connection.execute(
            text("UPDATE papers SET library_id = :id WHERE library_id IS NULL"),
            {"id": default_library_id},
        )
        connection.execute(
            text("UPDATE conversations SET library_id = :id WHERE library_id IS NULL"),
            {"id": default_library_id},
        )
        connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_papers_library_id "
                "ON papers (library_id)"
            )
        )
        connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_conversations_library_id "
                "ON conversations (library_id)"
            )
        )
