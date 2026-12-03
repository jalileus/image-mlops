"""
Сбор новых данных (симуляция поступления батчей) для Airflow DAG

Источник: CIFAR-10 (data/processed/train.csv)

Каждый запуск DAG получает следующий батч из 500 изображений, Обучение запускается только после накопления RETRAIN_THRESHOLD_IMAGES новых изображений
"""

import subprocess
import sys
import pandas as pd

from datetime import datetime, timezone
from pathlib import Path
from database import init_database
from db_logging import log_data_quality
from preprocessing import (
    validate_image,
    calculate_image_hash,
    preprocess_split,
    update_batch_registry,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BATCH_DIR = PROJECT_ROOT / "data" / "batches"

TRAIN_POOL_CSV = PROCESSED_DIR / "train.csv" # Источник
AVAILABLE_CSV = PROCESSED_DIR / "train_available.csv"   
ARRIVAL_STATE_CSV = BATCH_DIR / "arrival_state.csv"        

BATCHES_PER_RUN = 1 # Батчей за один запуск DAG
RETRAIN_THRESHOLD_IMAGES = 2500 

ARRIVAL_COLUMNS = [
    "batch_id",
    "arrived_at",
    "received_images",
    "valid_images",
    "invalid_images",
    "duplicate_images",
    "used_in_training",
    "trained_at",
]
AVAILABLE_COLUMNS = [
    "image_id",
    "image_path",
    "label",
    "class_name",
    "split",
    "batch_id",
    "image_hash",
]


def get_ts():
    return datetime.now(timezone.utc).isoformat()


def run_script(script_name):
    subprocess.run(
        [sys.executable, str(SRC_DIR / script_name)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def bootstrap():
    """
    Однократная подготовка: БД качества, (при отсутствии) загрузка и экспорт CIFAR-10,
    очистка фиксированных validation/test выборок
    """
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    init_database()

    if not TRAIN_POOL_CSV.exists():
        print("Source pool not found: downloading and exporting CIFAR-10...")
        run_script("download_data.py")
        run_script("prepare_dataset.py")
    else:
        print("Source pool already exists, skipping download/export")

    fixed_splits = [
        split
        for split in ["validation", "test"]
        if not (PROCESSED_DIR / f"{split}_clean.csv").exists()
    ]
    if fixed_splits:
        results = [preprocess_split(split) for split in fixed_splits]
        update_batch_registry(results)
    else:
        print("Validation/test splits already cleaned")


def load_arrival_state():
    if ARRIVAL_STATE_CSV.exists():
        return pd.read_csv(ARRIVAL_STATE_CSV)
    return pd.DataFrame(columns=ARRIVAL_COLUMNS)


def used_mask(state):
    return state["used_in_training"].astype(str).str.lower() == "true"


def process_batch(batch_id, pool):
    batch_df = pool[pool["batch_id"] == batch_id].copy()

    results = [validate_image(PROJECT_ROOT / path) for path in batch_df["image_path"]]
    batch_df["valid"] = [result["valid"] for result in results]

    if AVAILABLE_CSV.exists():
        known_hashes = set(pd.read_csv(AVAILABLE_CSV)["image_hash"])
    else:
        known_hashes = set()

    hashes = []
    duplicates = []
    for relative_path, is_valid in zip(batch_df["image_path"], batch_df["valid"]):
        if not is_valid:
            hashes.append(None)
            duplicates.append(False)
            continue
        image_hash = calculate_image_hash(PROJECT_ROOT / relative_path)
        duplicates.append(image_hash in known_hashes)
        known_hashes.add(image_hash)
        hashes.append(image_hash)

    batch_df["image_hash"] = hashes
    batch_df["is_duplicate"] = duplicates

    clean_df = batch_df[batch_df["valid"] & ~batch_df["is_duplicate"]]
    clean_df[AVAILABLE_COLUMNS].to_csv(
        AVAILABLE_CSV,
        mode="a",
        header=not AVAILABLE_CSV.exists(),
        index=False,
    )

    stats = {
        "batch_id": batch_id,
        "arrived_at": get_ts(),
        "received_images": len(batch_df),
        "valid_images": len(clean_df),
        "invalid_images": int((~batch_df["valid"]).sum()),
        "duplicate_images": int(batch_df["is_duplicate"].sum()),
        "used_in_training": False,
        "trained_at": None,
    }

    log_data_quality(
        batch_id=batch_id,
        received_images=stats["received_images"],
        valid_images=stats["valid_images"],
        invalid_images=stats["invalid_images"],
        duplicate_images=stats["duplicate_images"],
    )

    print(
        f"Batch {batch_id}: received={stats['received_images']}, "
        f"valid={stats['valid_images']}, invalid={stats['invalid_images']}, "
        f"duplicates={stats['duplicate_images']}"
    )
    return stats


def collect_new_batches(batches_per_run=BATCHES_PER_RUN):
    """
    Получение следующих батчей из пула (симуляция поступления новых данных)
    """
    pool = pd.read_csv(TRAIN_POOL_CSV)
    state = load_arrival_state()
    arrived = set(state["batch_id"])

    pending = sorted(b for b in pool["batch_id"].unique() if b not in arrived)
    if not pending:
        print("All training batches have already arrived")
        return []

    new_batches = pending[:batches_per_run]
    for batch_id in new_batches:
        stats = process_batch(batch_id, pool)
        new_row = pd.DataFrame([stats], columns=ARRIVAL_COLUMNS)
        state = new_row if state.empty else pd.concat([state, new_row], ignore_index=True)
        state.to_csv(ARRIVAL_STATE_CSV, index=False)

    return new_batches


def count_new_images():
    state = load_arrival_state()
    if state.empty:
        return 0
    return int(state.loc[~used_mask(state), "valid_images"].sum())


def should_train(threshold=RETRAIN_THRESHOLD_IMAGES):
    new_images = count_new_images()
    print(f"New images since last training: {new_images} (threshold: {threshold})")
    return new_images >= threshold


def mark_batches_used():
    state = load_arrival_state()
    if state.empty:
        return
    unused = ~used_mask(state)
    state["trained_at"] = state["trained_at"].astype(object)
    state.loc[unused, "trained_at"] = get_ts()
    state["used_in_training"] = True
    state.to_csv(ARRIVAL_STATE_CSV, index=False)
    print(f"Marked {int(unused.sum())} batches as used in training")


if __name__ == "__main__":
    bootstrap()
    collect_new_batches()
    should_train()