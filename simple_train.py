#!/usr/bin/env python3
"""
Kannada Handwriting Recognition (Single Character CNN + Word/Sentence Inference)
"""

import os
import sys
import time
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import torchvision.transforms as T
import cv2
from PIL import Image
import numpy as np

# Add src to path
sys.path.append('src')

from data.dataset import create_dataloaders
from models.cnn import ImprovedKannadaCNN, KannadaCNN


# -------------------------------------------------------------------
# ACCURACY FUNCTION
# -------------------------------------------------------------------
def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


# -------------------------------------------------------------------
# TRAINING & EVALUATION (same as before)
# -------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, device, scaler, loss_fn):
    model.train()
    total_loss, total_acc = 0.0, 0.0
    for imgs, labels in tqdm(loader, desc="train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            _, logits = model(imgs)
            loss = loss_fn(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * imgs.size(0)
        total_acc += accuracy_from_logits(logits, labels) * imgs.size(0)
    return total_loss / len(loader.dataset), total_acc / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_loss, total_acc = 0.0, 0.0
    for imgs, labels in tqdm(loader, desc="val", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        _, logits = model(imgs)
        loss = loss_fn(logits, labels)
        total_loss += loss.item() * imgs.size(0)
        total_acc += accuracy_from_logits(logits, labels) * imgs.size(0)
    return total_loss / len(loader.dataset), total_acc / len(loader.dataset)


# -------------------------------------------------------------------
# NEW PART: WORD/SENTENCE RECOGNITION USING SLIDING WINDOW
# -------------------------------------------------------------------
@torch.no_grad()
def recognize_word(model, image_path, label_map, device, image_size=64, step=32):
    """
    Recognize Kannada word/sentence using single-character CNN model.
    Splits word image into overlapping crops, predicts each, and joins text.
    """
    model.eval()

    # Load and preprocess image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape

    transform = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229])
    ])

    text = ""
    for x in range(0, w - image_size, step):
        crop = img[0:h, x:x + image_size]
        pil_img = Image.fromarray(crop)
        tensor = transform(pil_img).unsqueeze(0).to(device)

        _, logits = model(tensor)
        pred = logits.argmax(dim=1).item()

        # Convert numeric prediction to actual Kannada character
        char = label_map.get(pred, "?")
        text += char

    return text


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_dir", type=str, default="checkpoints")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--image_size", type=int, default=64)
    p.add_argument("--use_improved_model", action="store_true")
    p.add_argument("--test_image", type=str, help="Path to Kannada word image for recognition", default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data transforms
    train_tfms = T.Compose([
        T.Grayscale(1),
        T.Resize((args.image_size, args.image_size)),
        T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        T.RandomApply([T.GaussianBlur(3)], p=0.3),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229])
    ])
    val_tfms = T.Compose([
        T.Grayscale(1),
        T.Resize((args.image_size, args.image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229])
    ])

    bundle = create_dataloaders(args.data_dir, train_tfms, val_tfms, batch_size=args.batch_size)
    print(f"Dataset loaded: {bundle.num_classes} classes")

    # Model selection
    if args.use_improved_model:
        model = ImprovedKannadaCNN(in_channels=1, embedding_dim=256, num_classes=bundle.num_classes).to(device)
    else:
        model = KannadaCNN(in_channels=1, embedding_dim=256, num_classes=bundle.num_classes).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    os.makedirs(args.out_dir, exist_ok=True)
    best_acc = 0.0
    best_path = Path(args.out_dir) / "best_cnn.pt"

    print(f"Starting training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, bundle.train, optimizer, device, scaler, loss_fn)
        va_loss, va_acc = evaluate(model, bundle.val, device, loss_fn)
        scheduler.step()
        print(f"Epoch {epoch}/{args.epochs} | Train {tr_acc:.4f} | Val {va_acc:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), best_path)
            print("✅ Best model saved")

    print(f"\nTraining done. Best acc: {best_acc:.4f}")

    # -------------------------
    # OPTIONAL: WORD RECOGNITION TEST
    # -------------------------
    if args.test_image:
        print(f"\n🧾 Recognizing word from image: {args.test_image}")
        # Example label map — replace with your dataset mapping
        label_map = {i: chr(3200 + i) for i in range(bundle.num_classes)}
        model.load_state_dict(torch.load(best_path, map_location=device))
        text = recognize_word(model, args.test_image, label_map, device)
        print(f"📝 Predicted text: {text}")


if __name__ == "__main__":
    main()
