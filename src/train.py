"""
Скрипт для обучения модели с логированием в MLflow
"""

import pandas as pd
import time
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path

from dataset import create_dataloaders
from model import build_model
from evaluate import evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 0.001
NUM_CLASSES = 10
MODEL_NAME = "cifar10-resnet18"
CHECKPOINT_PATH = MODEL_DIR / "resnet18_baseline.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Конфигурация MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CIFAR10-Image-Classification")
client = MlflowClient()


def train_model():
    """
    Функция для обучения модели (resnet18) на датасете CIFAR-10
    return: версия обученой модели-кандидата
    """

    train_loader, validation_loader, test_loader = create_dataloaders(
        batch_size=BATCH_SIZE
    )

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(validation_loader.dataset))
    print("Test images:", len(test_loader.dataset))
    if DEVICE.type == "cuda":
        print("Training on:", torch.cuda.get_device_name(0))
    else:
        print("Training on:", DEVICE)

    model = build_model(num_classes=NUM_CLASSES)
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    best_accuracy = -1.0
    history = []

    with mlflow.start_run(run_name="resnet18-baseline-training"):

        # Логирование гиперпараметров
        mlflow.log_params({
            "model": "ResNet18",
            "dataset": "CIFAR-10",
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW",
            "loss_function": "CrossEntropyLoss",
            "scheduler": "CosineAnnealingLR",
            "device": str(DEVICE),
        })

        print("\ntraining started...")
        for epoch in range(EPOCHS):
            start_time = time.time()
            model.train()
            running_loss = 0.0
            total_images = 0

            for batch_index, (images, labels) in enumerate(train_loader):
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * images.size(0)
                total_images += images.size(0)

                if (batch_index + 1) % 100 == 0:
                    print(
                        f"Epoch [{epoch + 1}/{EPOCHS}] "
                        f"Batch [{batch_index + 1}/{len(train_loader)}]"
                    )

            train_loss = running_loss / total_images

            # Оценка модели на валидационных
            val_metrics = evaluate_model(
                model,
                validation_loader,
                criterion,
                DEVICE,
                NUM_CLASSES,
            )

            scheduler.step()
            epoch_time = time.time() - start_time
            current_lr = optimizer.param_groups[0]["lr"]

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "validation_loss": val_metrics["loss"],
                    "validation_accuracy": val_metrics["accuracy"],
                    "validation_macro_precision": val_metrics["macro_precision"],
                    "validation_macro_recall": val_metrics["macro_recall"],
                    "validation_macro_f1": val_metrics["macro_f1"],
                    "learning_rate": current_lr,
                },
                step=epoch + 1,
            )

            print(f"Epoch {epoch + 1}/{EPOCHS}")
            print(f"Training loss:   {train_loss:.4f}")
            print(f"Validation loss: {val_metrics['loss']:.4f}")
            print(f"Accuracy:        {val_metrics['accuracy']:.4f}")
            print(f"Macro precision: {val_metrics['macro_precision']:.4f}")
            print(f"Macro recall:    {val_metrics['macro_recall']:.4f}")
            print(f"Macro F1:        {val_metrics['macro_f1']:.4f}")
            print(f"Learning rate:   {current_lr:.6f}")
            print(f"Time:            {epoch_time:.1f} seconds")

            # Метрики эпохи
            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": val_metrics["loss"],
                "accuracy": val_metrics["accuracy"],
                "macro_precision": val_metrics["macro_precision"],
                "macro_recall": val_metrics["macro_recall"],
                "macro_f1": val_metrics["macro_f1"],
                "learning_rate": current_lr,
                "epoch_seconds": epoch_time,
            })

            # Сохранение лучшей модели на основе accuracy
            if val_metrics["accuracy"] > best_accuracy:
                best_accuracy = val_metrics["accuracy"]
                checkpoint = {
                    "model_state_dict": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "epoch": epoch + 1,
                    "validation_metrics": val_metrics,
                    "num_classes": NUM_CLASSES,
                    "architecture": "resnet18_cifar",
                }

                torch.save(checkpoint, CHECKPOINT_PATH)
                print(f"New best model saved: {CHECKPOINT_PATH}")

        # Сохранение истории обучения
        pd.DataFrame(history).to_csv(REPORT_DIR / "training_history.csv", index=False)

        checkpoint = torch.load(
            CHECKPOINT_PATH, map_location=DEVICE, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        # Логирование лучших валидационных метрик, артефактов обучения и лучшей модели
        mlflow.log_metrics(
            {f"best_{name}": value for name, value in checkpoint["validation_metrics"].items()}
        )
        mlflow.log_artifact(str(CHECKPOINT_PATH), artifact_path="checkpoints")
        mlflow.log_artifact(str(REPORT_DIR / "training_history.csv"), artifact_path="reports")

        # Регистрация новой обученной модели
        model_info = mlflow.pytorch.log_model(
           pytorch_model=model,
           artifact_path="model",
           registered_model_name=MODEL_NAME
        )

        candidate_version = model_info.registered_model_version
        if candidate_version is None:
            raise RuntimeError("MLflow did not return a registered model version")

        client.set_registered_model_alias(
           name=MODEL_NAME,
           alias="candidate",
           version=candidate_version
        )

        client.set_model_version_tag(
           name=MODEL_NAME,
           version=candidate_version,
           key="role",
           value="candidate"
        )

        print("\nTraining finished successfully!")
        print("Best validation accuracy:", best_accuracy)
        print("Checkpoint:", CHECKPOINT_PATH)
        print("Registered candidate version:", candidate_version)

    print("MLflow run completed.")
    return str(candidate_version)

if __name__ == "__main__":
    train_model()
