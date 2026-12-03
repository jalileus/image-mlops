"""
Основной пайплайн обучения и продвижения модели

Первый запуск:
    - Инициализация production-модели из уже зарегистрированной модели
      или обучение и регистрация исходной модели

Последующие запуски:
    - Обучение модели-кандидата.
    - Сравнение с текущей production-моделью.
    - Продвижение в production при улучшении метрик.
"""

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException

from train import train_model
from model_comparison import compare_models
from db_logging import create_pipeline_run, finish_pipeline_run

from datetime import datetime, timezone


MODEL_NAME = "cifar10-resnet18"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient(tracking_uri="sqlite:///mlflow.db")


def get_production_model():
    try:
        return client.get_model_version_by_alias(name=MODEL_NAME, alias="production")
    except MlflowException as exc:
        if (
            "RESOURCE_DOES_NOT_EXIST" in str(exc)
            or "not found" in str(exc).lower()
        ):
            return None
        raise


def get_registered_versions():
    return client.search_model_versions(
        filter_string=f"name='{MODEL_NAME}'"
        )


def set_production_alias(version):
    client.set_registered_model_alias(
        name=MODEL_NAME, 
        alias="production", 
        version=str(version)
    )

    client.set_model_version_tag(
        name=MODEL_NAME, 
        version=str(version), key="role", 
        value="production"
    )

    print(f"Model version {version} is now production")


def run_pipeline():
    """
    Выполнение пайплайна обучения и продвижения модели
    """

    print("\nStarting MLOps pipeline...")

    # Запись о запуске в отдельную базу данных
    started_at = datetime.now(timezone.utc)
    run_id = create_pipeline_run()

    candidate_version = None
    production_version = None
    promotion_decision = None

    try:
        production = get_production_model()
        # Первый запуск
        if production is None: 
            print("\nNo production model found")

            registered_versions = get_registered_versions()
            # Модель уже зарегистрирована
            if registered_versions:
                latest_version = max(
                    registered_versions, key=lambda version: int(version.version)
                )
                print("Existing registered model found:", latest_version.version)
                set_production_alias(latest_version.version)
                production_version = str(latest_version.version)
                promotion_decision = "EXISTING"
                print("\nInitial production model established")
            else:
                print("No registered models found. " "Training the initial model...")
                candidate_version = train_model()
                set_production_alias(candidate_version)
                production_version = candidate_version
                promotion_decision = "INITIALIZED"
                print("\nInitial production model established")

        # Последующие запуски, production-модель уже существует
        else:
            production_version = str(production.version)
            print("\nCurrent production version:", production.version)
            print("\nTraining a new candidate model...")
    
            candidate_version = train_model()
    
            print("\nNew candidate version:", candidate_version)
            print("\nComparing candidate against production...")
    
            comparison_result = compare_models(
                candidate_version,
                pipeline_run_id=run_id,
            )
            promotion_decision = comparison_result["decision"]
            new_production = get_production_model()
            production_version = str(new_production.version)
            print("\nComparison decision:", promotion_decision)
            print("Current production version:", production_version)

        # Завершение пайплайна
        finish_pipeline_run(
            run_id=run_id,
            status="SUCCESS",
            candidate_version=candidate_version,
            production_version=production_version,
            promotion_decision=promotion_decision,
            started_at=started_at,
        )
        print("\nPipeline completed successfully!")

    except Exception as exc:
        finish_pipeline_run(
            run_id=run_id,
            status="FAILED",
            candidate_version=candidate_version,
            production_version=production_version,
            promotion_decision=promotion_decision,
            error_message=str(exc),
            started_at=started_at,
        )
        print("\nPipeline failed:", str(exc))
        raise


if __name__ == "__main__":
    run_pipeline()
