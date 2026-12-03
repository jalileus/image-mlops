"""
Скрипт добавления логирования дазы данных
"""

from datetime import datetime, timezone
from database import local_session
from db_orm import (
    PipelineRun,
    DataQualityMetric,
    ModelEvaluation,
)


def create_pipeline_run(production_version=None):
    # через контекст-менеджер
    with local_session() as session:
        run = PipelineRun(
            status="RUNNING",
            production_version=(
                str(production_version) if production_version is not None else None
            ),
        )
        session.add(run)
        session.commit()
        session.refresh(run)

        return run.id


def finish_pipeline_run(
    run_id,
    status,
    candidate_version=None,
    production_version=None,
    promotion_decision=None,
    error_message=None,
    started_at=None,
):
    with local_session() as session:
        run = session.get(PipelineRun, run_id)
        if run is None:
            raise ValueError(f"Pipeline run {run_id} not found")

        finished_at = datetime.now(timezone.utc)
        run.finished_at = finished_at
        run.status = status
        run.candidate_version = (
            str(candidate_version) if candidate_version is not None else None
        )
        run.production_version = (
            str(production_version)
            if production_version is not None
            else run.production_version
        )
        run.promotion_decision = promotion_decision
        run.error_message = error_message

        if started_at is not None:
            run.duration_seconds = (finished_at - started_at).total_seconds()

        session.commit()


def log_data_quality(
    batch_id,
    received_images,
    valid_images,
    invalid_images,
    duplicate_images,
):
    with local_session() as session:
        metric = (
            session.query(DataQualityMetric)
            .filter(DataQualityMetric.batch_id == str(batch_id))
            .order_by(DataQualityMetric.id.desc())
            .first()
        )

        if metric is None:
            metric = DataQualityMetric(batch_id=str(batch_id))
            session.add(metric)

        # Метрики батча
        metric.received_images = int(received_images)
        metric.valid_images = int(valid_images)
        metric.invalid_images = int(invalid_images)
        metric.duplicate_images = int(duplicate_images)
        metric.processed_at = datetime.now(timezone.utc)

        session.commit()


def log_model_evaluation(
    model_version,
    evaluation_type,
    metrics,
    pipeline_run_id=None,
):
    with local_session() as session:
        evaluation = ModelEvaluation(
            pipeline_run_id=pipeline_run_id,
            model_version=str(model_version),
            evaluation_type=evaluation_type,
            accuracy=metrics.get("accuracy"),
            macro_precision=metrics.get("macro_precision"),
            macro_recall=metrics.get("macro_recall"),
            macro_f1=metrics.get("macro_f1"),
        )
        session.add(evaluation)
        session.commit()
