"""
Скрипт для управления подключениями к базе данных и сессиями SQLAlchemy.
"""

from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "mlops_quality.db"
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"


engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)
local_session = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)
base = declarative_base()  # Базовый класс для ORM-моделей


def init_database():
    base.metadata.create_all(bind=engine)


def get_db_session():
    session = local_session()
    try:
        yield session
    finally:
        session.close()
