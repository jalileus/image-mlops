"""
Скрипт для подготовки датасета CIFAR-10 к обучению, валидации и тестированию, CSV и батчей
"""

import pandas as pd
import random
from pathlib import Path
from torchvision.datasets import CIFAR10


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGES_DIR = PROCESSED_DIR / "images"

TRAIN_DIR = IMAGES_DIR / "train"
VAL_DIR = IMAGES_DIR / "validation"
TEST_DIR = IMAGES_DIR / "test"

SEED = 42
VALIDATION_SIZE = 5000  

# Создание директорий для обучения, валидации и тестирования
for directory in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

train_dataset = CIFAR10(root=str(RAW_DIR), train=True, download=False)
test_dataset = CIFAR10(root=str(RAW_DIR), train=False, download=False)
classes = train_dataset.classes

indices = list(range(len(train_dataset)))

random.seed(SEED) 
random.shuffle(indices)

val_indices = indices[:VALIDATION_SIZE]
train_indices = indices[VALIDATION_SIZE:]

print(f"Training: {len(train_indices)}")
print(f"Validation: {len(val_indices)}")
print(f"Test: {len(test_dataset)}")


def export_images(dataset, indices, output_dir, split):
    records = []
    for position, original_idx in enumerate(indices):
        image, label = dataset[original_idx]
        filename = f"{split}_{original_idx:05d}.png"
        image_path = output_dir / filename
        image.save(image_path)
        records.append(
            {
                "image_id": filename,
                "image_path": str(image_path.relative_to(PROJECT_ROOT)).replace(
                    "\\", "/"
                ),
                "label": int(label),
                "class_name": classes[label],
                "split": split,
                "batch_id": f"{split}_{position // 500:03d}", # Каждый батч содержит 500 изображений
            }
        )

        if (position + 1) % 5000 == 0:
            print(f"{split}: {position + 1} images exported")

    return records

print("\nExporting images started:")
train_records = export_images(train_dataset, train_indices, TRAIN_DIR, "train")
val_records = export_images(train_dataset, val_indices, VAL_DIR, "validation")
test_records = export_images(test_dataset, range(len(test_dataset)), TEST_DIR, "test")

# Создание датафреймов
train_df = pd.DataFrame(train_records)
val_df = pd.DataFrame(val_records)
test_df = pd.DataFrame(test_records)

# CSV
train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
val_df.to_csv(PROCESSED_DIR / "validation.csv", index=False)
test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)


batch_records = []
for split, dataframe in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df),
]:
    for batch_id, group in dataframe.groupby("batch_id"):
        batch_records.append(
            {
                "batch_id": batch_id,
                "split": split,
                "num_images": len(group),
                "processed": True,
            }
        )

batch_df = pd.DataFrame(batch_records)
batch_df.to_csv(PROJECT_ROOT / "data" / "batches" / "batch_registry.csv", index=False)


print("\nExport done!")
print(f"Training images: {len(train_df)}")
print(f"Validation images: {len(val_df)}")
print(f"Test images: {len(test_df)}")

print("\nClass distribution:")
print(train_df["class_name"].value_counts())

print("\nCSV files saved in:", PROCESSED_DIR)
print("Batch registry saved in:", PROJECT_ROOT / "data" / "batches")
