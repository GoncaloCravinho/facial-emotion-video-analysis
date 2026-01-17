from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report

from src.data_utils import get_fer2013_dataloaders, get_rafdb_test_loader
from src.model import create_model
from src.utils.device import get_device


CHECKPOINT_PATH = Path("checkpoints/best_model_multidataset.pt")



# Generic evaluation for error analysis
def analyze_loader(model, dataloader, device, name):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Analyzing {name}"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    class_names = dataloader.dataset.classes

    print(f"\n==============================")
    print(f"📊 {name} — Classification Report")
    print(f"==============================\n")

    print(
        classification_report(
            all_labels,
            all_preds,
            target_names=class_names,
            digits=3,
        )
    )

    print(f"\n==============================")
    print(f"📉 {name} — Confusion Matrix")
    print(f"==============================\n")

    cm = confusion_matrix(all_labels, all_preds)
    print(cm)


# Main analysis pipeline
def main():
    device = get_device()

    # Load model
    model, _ = create_model(
        num_classes=7,
        freeze_backbone=True
    )

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.to(device)

    # FER-2013 analysis
    _, _, fer_test_loader = get_fer2013_dataloaders()
    analyze_loader(model, fer_test_loader, device, "FER-2013")

    # RAF-DB analysis (with BN adaptation)
    raf_test_loader = get_rafdb_test_loader()

    print("\n🔄 Adapting BatchNorm for RAF-DB...\n")
    model.train()
    with torch.no_grad():
        for images, _ in tqdm(raf_test_loader, desc="BN Adaptation"):
            images = images.to(device)
            model(images)
    model.eval()

    analyze_loader(model, raf_test_loader, device, "RAF-DB")


if __name__ == "__main__":
    main()
