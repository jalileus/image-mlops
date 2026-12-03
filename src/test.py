"""
Скрипт для финального тестирования модели, результаты тестирования сохраняются в MLflow
"""

import torch
import torch.nn as nn
import pandas as pd
import mlflow

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from dataset import create_dataloaders
from model import build_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "resnet18_baseline.pth"

REPORT_DIR = PROJECT_ROOT / "reports" / "test"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# Конфигурация MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CIFAR10-Image-Classification")


def test_model():
    """
    Функция для тестирования модели (resnet18)
    """
    
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}. " "Run training.py first."
        )

    print("Final testing on the test dataset using the best model checkpoint...")

    _, _, test_loader = create_dataloaders()
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = build_model(num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            predictions = torch.argmax(outputs, dim=1)
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    metrics = {
        "test_loss": total_loss / len(test_loader.dataset),
        "test_accuracy": accuracy_score(all_labels, all_predictions),
    }

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=list(range(checkpoint["num_classes"])),
        average="macro",
        zero_division=0,
    )

    metrics.update(
        {
            "test_macro_precision": precision,
            "test_macro_recall": recall,
            "test_macro_f1": f1,
        }
    )

    # Отчет классификации
    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(checkpoint["num_classes"])),
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    # Матрица ошибок
    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(checkpoint["num_classes"])),
    )

    predictions_path = REPORT_DIR / "test_predictions.csv"
    pd.DataFrame(
        {
            "true_label": all_labels,
            "predicted_label": all_predictions,
        }
    ).to_csv(predictions_path, index=False)

    report_path = REPORT_DIR / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")

    matrix_path = REPORT_DIR / "confusion_matrix.csv"
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(matrix_path)

    # Логирование результатов тестирования в отдельном запуске MLflow
    with mlflow.start_run(run_name="resnet18-baseline-test"):
        mlflow.log_params(
            {
                "model": "ResNet18",
                "dataset": "CIFAR-10",
                "evaluation_split": "test",
                "checkpoint_epoch": checkpoint["epoch"],
                "checkpoint_path": str(MODEL_PATH),
                "device": str(DEVICE),
                "test_samples": len(test_loader.dataset),
            }
        )

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(predictions_path), artifact_path="test_results")
        mlflow.log_artifact(str(report_path), artifact_path="test_results")
        mlflow.log_artifact(str(matrix_path), artifact_path="test_results")

        print("\nMLflow testing run completed.")

    print("\nFinal test results:")
    print("Checkpoint epoch:", checkpoint["epoch"])

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification report:")
    print(report)

    return metrics, all_labels, all_predictions


if __name__ == "__main__":
    test_model()
