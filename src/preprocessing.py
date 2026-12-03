"""
Скрипт для предобработки датасета: проверка изображений, удаление дубликатов и обновление реестра батчей
"""

import hashlib
import pandas as pd
from pathlib import Path
from PIL import Image, UnidentifiedImageError

from db_logging import log_data_quality


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
BATCH_DIR = DATA_DIR / "batches"

CSV_FILES = {
    "train": PROCESSED_DIR / "train.csv",
    "validation": PROCESSED_DIR / "validation.csv",
    "test": PROCESSED_DIR / "test.csv",
}

REGISTRY_FILE = BATCH_DIR / "batch_registry.csv"
IMAGE_SIZE = (32, 32) 


def validate_image(image_path):
    result = {
        "valid": False,
        "width": None,
        "height": None,
        "format": None,
        "error": None,
    }

    try:
        if not image_path.exists():
            raise FileNotFoundError("Image does not exist")
        
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            result["width"] = img.width
            result["height"] = img.height
            result["format"] = img.format

            if img.size != IMAGE_SIZE:
                raise ValueError(f"Unexpected dimensions: {img.size}")
            if img.mode != "RGB":
                raise ValueError(f"Unexpected image mode: {img.mode}")

        result["valid"] = True

    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as error:
        result["error"] = str(error)

    return result


def calculate_image_hash(image_path):
    """
    Вычисляет SHA256-хеш содержимого изображения,
    Идентичные файлы будут иметь одинаковые хеши
    """

    with open(image_path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def detect_duplicates(dataframe):
    hashes = []
    seen = set()
    duplicates = []

    for relative_path in dataframe["image_path"]:
        image_path = PROJECT_ROOT / relative_path
        if not image_path.exists():
            hashes.append(None)
            duplicates.append(False)
            continue
        image_hash = calculate_image_hash(image_path)
        hashes.append(image_hash)

        if image_hash in seen:
            duplicates.append(True)
        else:
            seen.add(image_hash)
            duplicates.append(False)

    dataframe["image_hash"] = hashes
    dataframe["is_duplicate"] = duplicates

    return dataframe


def preprocess_split(split_name):
    csv_path = CSV_FILES[split_name]
    print(f"\nProcessing {split_name}...")

    df = pd.read_csv(csv_path)
    original_count = len(df)    

    validation_results = []
    for relative_path in df["image_path"]:
        image_path = PROJECT_ROOT / relative_path
        validation_results.append(validate_image(image_path))

    validation_df = pd.DataFrame(validation_results)

    df["valid"] = validation_df["valid"]
    df["width"] = validation_df["width"]
    df["height"] = validation_df["height"]
    df["format"] = validation_df["format"]
    df["error"] = validation_df["error"]

    invalid_count = int((~df["valid"]).sum())

    # Обнаружение дубликатов внутри выборки
    valid_df = df[df["valid"]].copy()
    valid_df = detect_duplicates(valid_df) 

    df["is_duplicate"] = False
    df.loc[valid_df.index, "is_duplicate"] = valid_df["is_duplicate"]
    duplicate_count = int(valid_df["is_duplicate"].sum())

    for batch_id, batch_df in df.groupby("batch_id"):
        batch_invalid = int((~batch_df["valid"]).sum())
        batch_duplicates = int(batch_df["is_duplicate"].sum())

        batch_valid = int((batch_df["valid"] & ~batch_df["is_duplicate"]).sum())

        log_data_quality(
            batch_id=str(batch_id),
            received_images=len(batch_df),
            valid_images=batch_valid,
            invalid_images=batch_invalid,
            duplicate_images=batch_duplicates,
        )

    # Удаление дубликатов
    df = valid_df[~valid_df["is_duplicate"]].copy()

    output_path = PROCESSED_DIR / f"{split_name}_clean.csv"
    df.to_csv(output_path, index=False)

    print(f"Original records: {original_count}")
    print(f"Invalid images: {invalid_count}")
    print(f"Duplicates removed: {duplicate_count}")
    print(f"Final records: {len(df)}")
    print(f"Saved to: {output_path}")

    return {
        "split": split_name,
        "original": original_count,
        "invalid": int(invalid_count),
        "duplicates": int(duplicate_count),
        "final": len(df),
    }


def update_batch_registry(results):
    registry = pd.read_csv(REGISTRY_FILE)
    for result in results:
        split = result["split"]
        split_df = pd.read_csv(PROCESSED_DIR / f"{split}_clean.csv")
        valid_batches = set(split_df["batch_id"])
        mask = registry["split"] == split
        registry.loc[mask, "valid_images"] = (
            registry.loc[mask, "batch_id"]
            .map(split_df.groupby("batch_id").size())
            .fillna(0)
            .astype(int)
        )

        registry.loc[mask, "validated"] = True
        registry.loc[mask, "validation_status"] = (
            registry.loc[mask, "batch_id"]
            .isin(valid_batches)
            .map({True: "valid", False: "empty"})
        )

    registry.to_csv(REGISTRY_FILE, index=False)

    print("\nBatch registry updated")