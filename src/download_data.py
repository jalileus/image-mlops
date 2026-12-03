"""
Скрипт для загрузки датасета CIFAR-10 и вывода базовой информации о нем
"""

from pathlib import Path
from torchvision.datasets import CIFAR10
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading CIFAR-10 Dataset...")

train_dataset = CIFAR10(
    root=str(RAW_DIR),
    train=True,
    download=True
)
test_dataset = CIFAR10(
    root=str(RAW_DIR),
    train=False,
    download=True
)

print("\nDownload completed!")

print("\nDataset information:")
print(f"Training images: {len(train_dataset)}")
print(f"Test images: {len(test_dataset)}")
print(f"Classes: {train_dataset.classes}")
print(f"Number of classes: {len(train_dataset.classes)}")

# Количество изображений на класс
train_counts = Counter(train_dataset.targets)
test_counts = Counter(test_dataset.targets)

print("\nTraining distribution:")
for class_id, count in sorted(train_counts.items()):
    print(f"{train_dataset.classes[class_id]}: {count}")

print("\nTest distribution:")
for class_id, count in sorted(test_counts.items()):
    print(f"{test_dataset.classes[class_id]}: {count}")

image, label = train_dataset[0]
print("\nSample inspection:")
print(f"Image type: {type(image)}")
print(f"Image dimensions: {image.size}")
print(f"Image mode: {image.mode}")
print(f"Label: {label}")
print(f"Class: {train_dataset.classes[label]}")
