from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms

from src.model import create_model
from src.utils.device import get_device


# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

FER_DIR = PROJECT_ROOT / "data" / "raw" / "fer2013"
AFFECTNET_DIR = PROJECT_ROOT / "data" / "raw" / "affectnet_balanced"

CHECKPOINT_IN = PROJECT_ROOT / "checkpoints" / "best_model.pt"
CHECKPOINT_OUT = PROJECT_ROOT / "checkpoints" / "best_model_multidataset.pt"



# Config
NUM_EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 5e-6
IMAGE_SIZE = 224



# Transforms
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# Datasets
def get_datasets():
    fer_train = datasets.ImageFolder(
        root=FER_DIR / "train",
        transform=train_transform
    )

    affect_train = datasets.ImageFolder(
        root=AFFECTNET_DIR / "train",
        transform=train_transform
    )

    fer_val = datasets.ImageFolder(
        root=FER_DIR / "test",
        transform=eval_transform
    )

    mixed_train = ConcatDataset([
        fer_train,
        fer_train,
        affect_train,
    ])

    return mixed_train, fer_val



# Train / Validate
def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(train):
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total



# Main
def main():
    device = get_device()

    train_ds, val_ds = get_datasets()

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # Modelo base (FER)
    model, _ = create_model(
        num_classes=7,
        freeze_backbone=True
    )

    model.load_state_dict(torch.load(CHECKPOINT_IN, map_location=device))
    model.to(device)

    # Defreezing last block
    for block in model.backbone.features[-1:]:
        for param in block.parameters():
            param.requires_grad = True

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    best_val_loss = float("inf")

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_OUT)
            print("✔ Best multi-dataset model saved")


if __name__ == "__main__":
    main()
