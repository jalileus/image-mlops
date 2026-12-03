"""
Скрипт для валидации модели
"""

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


def evaluate_model(
    model,
    data_loader,
    criterion,
    device,
    num_classes=10,
):
    model = model.to(device)
    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            predictions = torch.argmax(outputs, dim=1)
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    average_loss = total_loss / len(data_loader.dataset)
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0,
    )

    return {
        "loss": float(average_loss),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }
