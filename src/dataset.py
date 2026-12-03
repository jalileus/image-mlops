"""
Скрипт для создания PyTorch Dataset, DataLoade и применения аугментации данныхr для CIFAR-10 с CSV-файлов
"""

import pandas as pd
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

BATCH_SIZE = 32
NUM_WORKERS = 0  

# Статистика каналов CIFAR-10
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


# Определение преобразований (аугментации и нормализации) 
train_transform = transforms.Compose(
    [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ]
)
evaluation_transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ]
)


class CIFARCSVData(Dataset):
    def __init__(self, csv_path, transform=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform
        self.image_paths = [PROJECT_ROOT / path for path in self.data["image_path"]]
        self.labels = self.data["label"].astype(int).tolist()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label = self.labels[index]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def create_dataloaders(batch_size=BATCH_SIZE):
    train_dataset = CIFARCSVData(
        PROCESSED_DIR / "train_available.csv", transform=train_transform
    )
    validation_dataset = CIFARCSVData(
        PROCESSED_DIR / "validation_clean.csv", transform=evaluation_transform
    )
    test_dataset = CIFARCSVData(
        PROCESSED_DIR / "test_clean.csv", transform=evaluation_transform
    )

    device = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=device,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device,
    )

    return train_loader, validation_loader, test_loader


if __name__ == "__main__":
    train_loader, validation_loader, test_loader = create_dataloaders()

    print("CUDA available:", torch.cuda.is_available())
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Test batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("\nBatch test:")
    print("Image tensor shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Image tensor type:", images.dtype)
    print("Labels type:", labels.dtype)
    print("First 10 labels:", labels[:10].tolist())
