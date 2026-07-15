from sqlalchemy import create_engine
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
