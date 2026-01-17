from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.data_utils import get_fer2013_dataloaders
from src.data_utils import get_rafdb_test_loader
from src.model import create_model
from src.utils.device import get_device


CHECKPOINT_PATH = Path("checkpoints/best_model_multidataset.pt")

def evaluate_loader(model, dataloader, device, name):
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Evaluating {name}"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    print(f"\n📊 Test Set Results ({name})")
    print(f"Test Loss: {avg_loss:.4f}")
    print(f"Test Acc : {accuracy:.4f}")


def evaluate():
    device = get_device()


    # Load model
    model, _ = create_model(
        num_classes=7,
        freeze_backbone=True
    )

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.to(device)


    # FER-2013 evaluation
    _, _, fer_test_loader = get_fer2013_dataloaders()
    evaluate_loader(model, fer_test_loader, device, "FER-2013")


    # RAF-DB evaluation (with BN adaptation)
    raf_test_loader = get_rafdb_test_loader()

    model.train()  # activate BatchNorm
    with torch.no_grad():
        for images, _ in tqdm(raf_test_loader, desc="Adapting BatchNorm (RAF-DB)"):
            images = images.to(device)
            model(images)
    model.eval()

    evaluate_loader(model, raf_test_loader, device, "RAF-DB")



if __name__ == "__main__":
    evaluate()
