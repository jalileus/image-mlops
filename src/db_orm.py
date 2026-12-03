"""
ORM-модели SQLAlchemy для хранения метаданных запусков пайплайна, метрик качества данных и результатов валидации/тестирования моделей
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey,
    Text,
)
from database import base


def get_ts():
    return datetime.now(timezone.utc)


# метаданные запусков пайплайна
class PipelineRun(base):
    __tablename__ = "pipeline_runs"
    id = Column(Integer, primary_key=True, index=True)

    started_at = Column(DateTime(timezone=True), default=get_ts)
    finished_at = Column(DateTime(timezone=True), nullable=True)
    duration_seconds = Column(Float, nullable=True)
    status = Column(String(30), nullable=False)
    production_version = Column(String(50), nullable=True)
    candidate_version = Column(String(50), nullable=True)
    promotion_decision = Column(String(30), nullable=True)
    error_message = Column(Text, nullable=True)


# Метрики качества данных
class DataQualityMetric(base):
    __tablename__ = "data_quality_metrics"
    id = Column(Integer, primary_key=True, index=True)

    batch_id = Column(String(100), nullable=False, index=True)
    received_images = Column(Integer, default=0)
    valid_images = Column(Integer, default=0)
    invalid_images = Column(Integer, default=0)
    duplicate_images = Column(Integer, default=0)
    processed_at = Column(DateTime(timezone=True), default=get_ts)


# Результаты валидации
class ModelEvaluation(base):
    __tablename__ = "model_evaluations"
    id = Column(Integer, primary_key=True, index=True)

    pipeline_run_id = Column(
        Integer,
        ForeignKey("pipeline_runs.id"), # PipelineRun формирует результаты оценки модели
        nullable=True,
    )
    model_version = Column(String(50), nullable=False)
    evaluation_type = Column(String(30), nullable=False)
    accuracy = Column(Float, nullable=True)
    macro_precision = Column(Float, nullable=True)
    macro_recall = Column(Float, nullable=True)
    macro_f1 = Column(Float, nullable=True)
    evaluated_at = Column(DateTime(timezone=True), default=get_ts)
