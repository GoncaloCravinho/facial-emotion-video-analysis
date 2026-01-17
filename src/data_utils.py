from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.utils.device import get_device


# Project paths (robust to working directory)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "fer2013"



# Image transforms
def get_transforms(image_size: int = 224):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet stats
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, eval_transform



# FER-2013 DataLoaders
def get_fer2013_dataloaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = 32,
    val_split: float = 0.2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    device = get_device()

    # Device-aware DataLoader settings
    pin_memory = device.type == "cuda"
    num_workers = 2 if device.type == "cuda" else 0

    train_transform, eval_transform = get_transforms()

    # Full training set (will be split into train/val)
    full_train_dataset = datasets.ImageFolder(
        root=data_dir / "train",
        transform=train_transform
    )

    # Test set (never touched during training)
    test_dataset = datasets.ImageFolder(
        root=data_dir / "test",
        transform=eval_transform
    )

    # Train / validation split
    val_size = int(len(full_train_dataset) * val_split)
    train_size = len(full_train_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size]
    )

    val_dataset.dataset.transform = eval_transform

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader

def get_rafdb_test_loader(
    batch_size: int = 32,
    image_size: int = 224,
):
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    RAF_DIR = PROJECT_ROOT / "data" / "raw" / "raf-db" / "test"

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = datasets.ImageFolder(
        root=RAF_DIR,
        transform=eval_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    return loader

