"""
train_image.py — Full end-to-end image classifier training.

Trains MobileNetV3-Small on the rhythmghai/ai-vs-real-images-dataset
with data augmentation, learning rate scheduling, and validation reporting.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report
import time
import numpy as np


def train_image_model(data_dir, output_path, epochs=10):
    print("=" * 60)
    print("  AI vs Real Image Classifier — Full Training Pipeline")
    print("=" * 60)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Device: {device}")

    # ── Data Augmentation for Training ──────────────────────────────
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # ── Load Full Dataset ───────────────────────────────────────────
    print(f"\n[1/5] Loading dataset from: {data_dir}")
    full_dataset = datasets.ImageFolder(data_dir, transform=train_transforms)
    class_names = full_dataset.classes
    print(f"      Classes: {class_names}")
    print(f"      Total images: {len(full_dataset)}")

    # ── Train/Val Split ─────────────────────────────────────────────
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Override val transforms (no augmentation)
    val_dataset.dataset = datasets.ImageFolder(data_dir, transform=val_transforms)

    print(f"      Train: {train_size} | Validation: {val_size}")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

    # ── Model Setup ─────────────────────────────────────────────────
    print("\n[2/5] Building MobileNetV3-Small (pretrained) ...")
    model = models.mobilenet_v3_small(weights='DEFAULT')

    # Freeze early layers, fine-tune classifier + last feature blocks
    for param in model.features[:8].parameters():
        param.requires_grad = False

    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([
        {'params': model.features[8:].parameters(), 'lr': 1e-4},
        {'params': model.classifier.parameters(), 'lr': 1e-3}
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    # ── Training Loop ───────────────────────────────────────────────
    print(f"\n[3/5] Training for {epochs} epochs...")
    since = time.time()
    best_acc = 0.0
    best_model_wts = None

    for epoch in range(epochs):
        print(f"\n  Epoch {epoch+1}/{epochs}")
        print("  " + "-" * 40)

        # --- Train Phase ---
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        train_loss = running_loss / train_size
        train_acc = running_corrects.double() / train_size

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = val_loss / val_size
        val_acc = val_corrects.double() / val_size

        scheduler.step()

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

        # Track best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = model.state_dict().copy()
            print(f"  [*] New best model (val_acc={val_acc:.4f})")

    time_elapsed = time.time() - since
    print(f"\n[4/5] Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"      Best validation accuracy: {best_acc:.4f}")

    # ── Final Classification Report ─────────────────────────────────
    print("\n  Final Validation Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # ── Save Best Model ─────────────────────────────────────────────
    print(f"[5/5] Saving best model to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if best_model_wts:
        model.load_state_dict(best_model_wts)

    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': class_names,
        'best_accuracy': float(best_acc),
        'epochs_trained': epochs
    }, output_path)

    print(f"      Model saved successfully!")
    print("=" * 60)
    return output_path


if __name__ == '__main__':
    data_dir = r"c:\Users\ASUS\Desktop\Fruitvision\datasets\images"
    output_path = r"models\image_classifier.pth"
    train_image_model(data_dir, output_path, epochs=10)
