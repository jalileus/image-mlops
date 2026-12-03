"""
Вспомогательный скрипт для pipeline.py, сравнение исходной модели с кандидатами и выбор лучшей версии для продвижения в production
"""

import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient

from pathlib import Path

from dataset import create_dataloaders
from evaluate import evaluate_model
from db_logging import log_model_evaluation

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "cifar10-resnet18"
NUM_CLASSES = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MIN_ACCURACY_IMPROVEMENT = 0.0

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CIFAR10-Image-Classification")
client = MlflowClient(tracking_uri="sqlite:///mlflow.db")


def compare_models(candidate_version: str, pipeline_run_id=None):
    # Текущая production-версия.
    production_info = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias="production",
    )

    candidate_version = str(candidate_version)
    production_version = str(production_info.version)

    if production_version == candidate_version:
        raise ValueError("Candidate and production refer to the same model")

    print(f"Production version: {production_version}")
    print(f"Candidate version: {candidate_version}")

    _, validation_loader, _ = create_dataloaders()

    production_model = mlflow.pytorch.load_model(
        f"models:/{MODEL_NAME}/{production_version}",
        map_location=DEVICE,
    )
    candidate_model = mlflow.pytorch.load_model(
        f"models:/{MODEL_NAME}/{candidate_version}",
        map_location=DEVICE,
    )

    criterion = nn.CrossEntropyLoss()
    print("Evaluating production model...")
    production_metrics = evaluate_model(
        production_model,
        validation_loader,
        criterion,
        DEVICE,
        NUM_CLASSES,
    )
    print("Evaluating candidate model...")
    candidate_metrics = evaluate_model(
        candidate_model,
        validation_loader,
        criterion,
        DEVICE,
        NUM_CLASSES,
    )

    # Результаты в отдельную базу данных
    log_model_evaluation(
        model_version=production_version,
        evaluation_type="production_validation",
        metrics=production_metrics,
        pipeline_run_id=pipeline_run_id,
    )

    log_model_evaluation(
        model_version=candidate_version,
        evaluation_type="candidate_validation",
        metrics=candidate_metrics,
        pipeline_run_id=pipeline_run_id,
    )

    # Основной критерий продвижения в production, валидационная точность ( accuracy)
    accuracy_improvement = (
        candidate_metrics["accuracy"] - production_metrics["accuracy"]
    )
    promoted = accuracy_improvement > MIN_ACCURACY_IMPROVEMENT
    decision = "PROMOTED" if promoted else "REJECTED"

    with mlflow.start_run(run_name="models-comparison"):
        mlflow.log_params(
            {
                "production_version": production_version,
                "candidate_version": candidate_version,
                "comparison_split": "validation",
                "primary_metric": "accuracy",
                "min_accuracy_improvement": MIN_ACCURACY_IMPROVEMENT,
            }
        )

        comparison_metrics = {}
        for name, value in production_metrics.items():
            comparison_metrics[f"production_{name}"] = value
        for name, value in candidate_metrics.items():
            comparison_metrics[f"candidate_{name}"] = value
        for name in production_metrics:
            comparison_metrics[f"improvement_{name}"] = (
                candidate_metrics[name] - production_metrics[name]
            )

        comparison_metrics["candidate_promoted"] = int(promoted)
        mlflow.log_metrics(comparison_metrics)
        mlflow.set_tag("promotion_decision", decision)
        mlflow.set_tag("production_version_before",production_version,)
        mlflow.set_tag("candidate_version",candidate_version,)

        # Продвижение кандидата в production.
        if promoted:
            client.set_registered_model_alias(
                name=MODEL_NAME,
                alias="production",
                version=candidate_version,
            )
            client.set_model_version_tag(
                name=MODEL_NAME,
                version=candidate_version,
                key="role",
                value="production",
            )
            client.set_model_version_tag(
                name=MODEL_NAME,
                version=production_version,
                key="role",
                value="previous_production",
            )
            print("Candidate promoted to production!")
        else:
            print("Candidate rejected!")

        print(f"Decision: {decision}")
        print(f"Accuracy improvement: {accuracy_improvement:.4f}")

    return {
        "decision": decision,
        "production_version_before": production_version,
        "candidate_version": candidate_version,
        "production_metrics": production_metrics,
        "candidate_metrics": candidate_metrics,
        "accuracy_improvement": accuracy_improvement,
    }

if __name__ == "__main__":
    print("Run this module through pipeline.py")
