from pathlib import Path
import argparse
import random
from backend.model import ResNet50_UNet_Attention
from backend.images import read_mask
from backend.preprocessing import prepare
from training.metrics import counts, report
from training.confusion import sha
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms, models
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import json
import time


# ============ FOCAL LOSS (Better for extreme imbalance) ============
class FocalLoss(nn.Module):
    """Focal Loss to handle extreme class imbalance - focuses on hard examples"""

    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Class weights
        self.gamma = gamma  # Focusing parameter
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


# ============ BOUNDARY-AWARE LOSS ============
def boundary_loss(pred, target, num_classes):
    """Emphasizes boundaries/edges - critical for thin walls"""
    pred_soft = torch.softmax(pred, dim=1)
    target_onehot = (
        F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    )

    # Sobel filters for edge detection
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
    ).view(1, 1, 3, 3)

    sobel_x = sobel_x.to(pred.device)
    sobel_y = sobel_y.to(pred.device)

    loss = 0
    for c in range(num_classes):
        pred_c = pred_soft[:, c : c + 1, :, :]
        target_c = target_onehot[:, c : c + 1, :, :]

        # Edge detection
        pred_edge_x = F.conv2d(pred_c, sobel_x, padding=1)
        pred_edge_y = F.conv2d(pred_c, sobel_y, padding=1)
        pred_edge = torch.sqrt(pred_edge_x**2 + pred_edge_y**2 + 1e-6)

        target_edge_x = F.conv2d(target_c, sobel_x, padding=1)
        target_edge_y = F.conv2d(target_c, sobel_y, padding=1)
        target_edge = torch.sqrt(target_edge_x**2 + target_edge_y**2 + 1e-6)

        # MSE on edges
        loss += F.mse_loss(pred_edge, target_edge)

    return loss / num_classes


# ============ WINDOW-SPECIFIC LOSS ============
def small_object_loss(pred, target, class_id, num_classes):
    """Extra penalty for missing small objects like windows"""
    pred_soft = torch.softmax(pred, dim=1)
    target_onehot = (
        F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    )

    # Focus on specific class (windows = class 3)
    pred_class = pred_soft[:, class_id, :, :]
    target_class = target_onehot[:, class_id, :, :]

    # Binary cross-entropy for this specific class
    bce_loss = F.binary_cross_entropy(pred_class, target_class, reduction="mean")

    return bce_loss


# ============ DATASET ============
class SegmentationDataset(Dataset):
    def __init__(self, img_root, mask_root, transform=None, augment=True):
        self.img_root = img_root
        self.mask_root = mask_root
        self.transform = transform  # For normalization only
        self.augment = augment

        self.image_paths = []
        for root, _, files in os.walk(img_root):
            for file in files:
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.image_paths.append(os.path.join(root, file))
        self.image_paths.sort()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        relative_path = os.path.relpath(img_path, self.img_root)
        mask_path = os.path.join(self.mask_root, relative_path)
        mask_path = os.path.splitext(mask_path)[0] + "_mask.png"

        with Image.open(img_path) as source:
            image, _ = prepare(source, "stretch")
        mask = Image.fromarray(read_mask(mask_path)).resize(
            (512, 512), Image.Resampling.NEAREST
        )

        # SYNCHRONIZED TRANSFORMS (apply same transform to both)
        if self.augment:
            # Resize both together

            # Random horizontal flip (same for both)
            if np.random.rand() > 0.5:
                image = transforms.functional.hflip(image)
                mask = transforms.functional.hflip(mask)

            # Random vertical flip (same for both)
            if np.random.rand() > 0.5:
                image = transforms.functional.vflip(image)
                mask = transforms.functional.vflip(mask)

            # AGGRESSIVE rotation - ANY angle from 0-360° for rotation invariance
            angle = np.random.uniform(0, 360)
            image = transforms.functional.rotate(
                image,
                angle,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=255,
            )  # Fill white
            mask = transforms.functional.rotate(
                mask, angle, fill=0
            )  # Fill black (background)

            # Color jitter (only for image)
            image = transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.2
            )(image)
        # Convert to tensor
        image = transforms.ToTensor()(image)

        # Normalize (only image)
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            )(image)

        # Process mask
        mask_np = np.array(mask)
        mask_tensor = torch.from_numpy(mask_np).long()

        return image, mask_tensor


def custom_collate(batch):
    images = torch.stack([item[0] for item in batch])
    masks = torch.stack([item[1] for item in batch])
    return images, masks


# ============ LOSS FUNCTIONS ============
def dice_loss(pred, target, num_classes, smooth=1):
    """Dice loss for better boundary detection"""
    pred = torch.softmax(pred, dim=1)
    target_onehot = (
        F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    )

    intersection = (pred * target_onehot).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()


# ============ TRAINING & VALIDATION ============
def train_epoch(
    model, dataloader, optimizer, criterion, device, num_classes, use_boundary_loss=True
):
    model.train()
    components = np.zeros(4)
    running_loss = 0.0
    matrix = np.zeros((5, 5), dtype=np.int64)

    for imgs, masks in tqdm(dataloader, desc="Training", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        outputs = F.interpolate(
            outputs, size=masks.shape[1:], mode="bilinear", align_corners=False
        )

        # Combined loss: CrossEntropy + Dice + Boundary + Window-specific
        ce_loss = criterion(outputs, masks)
        d_loss = dice_loss(outputs, masks, num_classes)

        if use_boundary_loss:
            b_loss = boundary_loss(outputs, masks, num_classes)
            w_loss = small_object_loss(
                outputs, masks, class_id=3, num_classes=num_classes
            )
            components += np.array(
                [v.item() for v in (ce_loss, d_loss, b_loss, w_loss)]
            ) * imgs.size(0)
            loss = ce_loss + d_loss + 0.2 * b_loss + 0.3 * w_loss
        else:
            loss = ce_loss + d_loss

        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

        preds = torch.argmax(outputs, dim=1)
        matrix += counts(masks.detach().cpu().numpy(), preds.detach().cpu().numpy())

    N = len(dataloader.dataset)
    print(
        json.dumps(
            dict(
                train_loss_components=dict(
                    zip(("ce", "dice", "boundary", "window"), (components / N).tolist())
                )
            )
        )
    )
    metrics = report(matrix)
    return (
        running_loss / N,
        metrics["foreground_f1"] or 0.0,
        metrics["foreground_iou"] or 0.0,
    )


def val_epoch(model, dataloader, criterion, device, num_classes):
    model.eval()
    running_loss = 0.0
    matrix = np.zeros((5, 5), dtype=np.int64)

    with torch.no_grad():
        for imgs, masks in tqdm(dataloader, desc="Validation", leave=False):
            imgs, masks = imgs.to(device), masks.to(device)

            outputs = model(imgs)
            outputs = F.interpolate(
                outputs, size=masks.shape[1:], mode="bilinear", align_corners=False
            )

            ce_loss = criterion(outputs, masks)
            d_loss = dice_loss(outputs, masks, num_classes)
            loss = ce_loss + d_loss

            running_loss += loss.item() * imgs.size(0)

            preds = torch.argmax(outputs, dim=1)
            matrix += counts(masks.cpu().numpy(), preds.cpu().numpy())

    N = len(dataloader.dataset)
    metrics = report(matrix)
    return (
        running_loss / N,
        metrics["foreground_f1"] or 0.0,
        metrics["foreground_iou"] or 0.0,
    )


# ============ VISUALIZATION ============
def visualize_predictions(
    model, dataloader, device, epoch, num_samples=5, save_path=None
):
    """Save side-by-side comparison: Original | Ground Truth | Prediction"""
    model.eval()

    images, masks = next(iter(dataloader))
    images, masks = images.to(device), masks.to(device)

    with torch.no_grad():
        outputs = model(images)
        outputs = F.interpolate(
            outputs, size=masks.shape[1:], mode="bilinear", align_corners=False
        )
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

    # Denormalize images
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    imgs = images.cpu().permute(0, 2, 3, 1).numpy()
    imgs_denorm = imgs * STD + MEAN
    masks = masks.cpu().numpy()

    num_samples = min(num_samples, len(imgs))

    # Create figure with better layout
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    # Color map: 0=black, 1=red(walls), 2=green(doors), 3=blue(windows), 4=yellow(floors)
    from matplotlib.colors import ListedColormap

    colors = ["black", "red", "green", "blue", "yellow"]
    cmap = ListedColormap(colors)

    for i in range(num_samples):
        # Original Image
        axes[i, 0].imshow(imgs_denorm[i].clip(0, 1))
        axes[i, 0].set_title(f"Original Image {i + 1}", fontsize=12, fontweight="bold")
        axes[i, 0].axis("off")

        # Ground Truth
        im1 = axes[i, 1].imshow(
            masks[i], cmap=cmap, vmin=0, vmax=4, interpolation="nearest"
        )
        axes[i, 1].set_title(
            "Ground Truth\n(Red=Walls, Green=Doors, Blue=Windows, Yellow=Floors)",
            fontsize=10,
            fontweight="bold",
        )
        axes[i, 1].axis("off")

        # Prediction
        im2 = axes[i, 2].imshow(
            preds[i], cmap=cmap, vmin=0, vmax=4, interpolation="nearest"
        )
        axes[i, 2].set_title(
            f"Prediction (Epoch {epoch})\n(Red=Walls, Green=Doors, Blue=Windows, Yellow=Floors)",
            fontsize=10,
            fontweight="bold",
        )
        axes[i, 2].axis("off")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved predictions to {save_path}")
        plt.close()
    else:
        plt.show()


def plot_training_history(history, save_path):
    """Generate 4-panel training history plot"""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Loss
    axes[0, 0].plot(epochs, history["train_loss"], "b-", label="Train", linewidth=2)
    axes[0, 0].plot(epochs, history["val_loss"], "r-", label="Validation", linewidth=2)
    axes[0, 0].set_title("Loss", fontsize=14, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Dice Score
    axes[0, 1].plot(epochs, history["train_dice"], "b-", label="Train", linewidth=2)
    axes[0, 1].plot(epochs, history["val_dice"], "r-", label="Validation", linewidth=2)
    axes[0, 1].set_title("Dice Coefficient", fontsize=14, fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Dice Score")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # IoU
    axes[1, 0].plot(epochs, history["train_iou"], "b-", label="Train", linewidth=2)
    axes[1, 0].plot(epochs, history["val_iou"], "r-", label="Validation", linewidth=2)
    axes[1, 0].set_title(
        "IoU (Intersection over Union)", fontsize=14, fontweight="bold"
    )
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("IoU Score")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Learning Rate
    axes[1, 1].semilogy(epochs, history["learning_rate"], "g-", linewidth=2)
    axes[1, 1].set_title("Learning Rate Schedule", fontsize=14, fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Learning Rate (log scale)")
    axes[1, 1].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training history to {save_path}")


# ============ MAIN ============
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--imagenet",
        action="store_true",
        help="Initialize from pretrained torchvision weights",
    )
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    root = args.manifest.parent
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    img_dir_train, mask_dir_train = root / "images/train", root / "masks/train"
    img_dir_val, mask_dir_val = root / "images/val", root / "masks/val"
    for r in rows:
        for kind in ("image", "mask"):
            if sha(root / r[kind]) != r[kind + "_sha256"]:
                raise ValueError("Dataset digest mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "configuration.json").write_text(
        json.dumps(
            dict(
                manifest=sha(args.manifest),
                seed=args.seed,
                torch=torch.__version__,
                device=str(device),
                epochs=args.epochs,
                imagenet=args.imagenet,
                preprocess="stretch",
            )
        )
    )
    # === DATA TRANSFORMS ===
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )

    # === DATASETS ===
    train_dataset = SegmentationDataset(
        img_dir_train, mask_dir_train, transform=normalize, augment=True
    )
    val_dataset = SegmentationDataset(
        img_dir_val, mask_dir_val, transform=normalize, augment=False
    )

    for split, dataset in (("train", train_dataset), ("val", val_dataset)):
        if {Path(p).resolve() for p in dataset.image_paths} != {
            (root / r["image"]).resolve() for r in rows if r["split"] == split
        }:
            raise ValueError("Dataset membership differs from manifest")
    print(f"Train: {len(train_dataset)} images | Val: {len(val_dataset)} images")

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("No data found! Check your paths.")
        exit(1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=custom_collate,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=custom_collate,
        num_workers=4,
        pin_memory=True,
    )

    # === MODEL WITH ATTENTION ===
    num_classes = 5  # 0=bg, 1=walls, 2=doors, 3=windows, 4=floors
    model = ResNet50_UNet_Attention(
        num_classes=num_classes,
        weights=models.ResNet50_Weights.DEFAULT if args.imagenet else None,
    ).to(device)

    # === CRITICAL: CLASS WEIGHTS FOR THIN FEATURES ===
    # Class mapping: 0=bg, 1=walls, 2=doors, 3=windows, 4=floors
    # Walls are thin lines (few pixels) - need high weight
    # Doors and windows are small features - need very high weight
    # Floors are large areas - normal weight
    class_weights = torch.tensor(
        [
            0.5,  # Class 0: Background (abundant, low weight)
            3.0,  # Class 1: Walls (CRITICAL - thin lines, high weight)
            3.5,  # Class 2: Doors (small features, high weight)
            5.0,  # Class 3: Windows (very small features, VERY high weight)
            1.0,  # Class 4: Floors (large areas, normal weight)
        ]
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # === TRAINING CONFIG ===
    epochs = args.epochs
    best_val_dice = -1.0
    patience = 10
    patience_counter = 0
    save_dir = str(args.out)
    os.makedirs(save_dir, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
        "train_iou": [],
        "val_iou": [],
        "learning_rate": [],
    }

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # === TRAINING LOOP ===
    print("\nStarting training with BOUNDARY-AWARE LOSS for thin walls...\n")

    for epoch in range(epochs):
        print(f"{'=' * 70}")
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"{'=' * 70}")

        # Train with boundary loss
        train_loss, train_dice, train_iou = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            num_classes,
            use_boundary_loss=True,
        )

        # Validate
        val_loss, val_dice, val_iou = val_epoch(
            model, val_loader, criterion, device, num_classes
        )

        current_lr = optimizer.param_groups[0]["lr"]

        # Store history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_dice"].append(train_dice)
        history["val_dice"].append(val_dice)
        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)
        history["learning_rate"].append(current_lr)

        print(
            f"Train - Loss: {train_loss:.4f} | Dice: {train_dice:.4f} | IoU: {train_iou:.4f}"
        )
        print(
            f"Val   - Loss: {val_loss:.4f} | Dice: {val_dice:.4f} | IoU: {val_iou:.4f}"
        )
        print(f"LR: {current_lr:.2e}")

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Save best model based on Dice score
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_dice": val_dice,
                    "val_iou": val_iou,
                },
                os.path.join(save_dir, "best_model.pth"),
            )
            print("Model improved and saved!")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("Early stopping triggered!")
                break

        # === SAVE VISUALIZATIONS EVERY 5 EPOCHS ===
        if (epoch + 1) % 5 == 0:
            pred_path = os.path.join(
                save_dir, f"predictions_epoch_{epoch + 1:03d}_{timestamp}.png"
            )
            visualize_predictions(
                model, val_loader, device, epoch + 1, num_samples=5, save_path=pred_path
            )

    # === FINAL OUTPUTS ===
    print("\nGenerating final plots...")

    # Save history JSON
    history_json = os.path.join(save_dir, f"history_{timestamp}.json")
    with open(history_json, "w") as f:
        json.dump({k: [float(v) for v in vs] for k, vs in history.items()}, f, indent=4)
    print(f"Saved history: {history_json}")

    # Save history plot
    history_plot = os.path.join(save_dir, f"training_history_{timestamp}.jpg")
    plot_training_history(history, history_plot)

    print(f"\nTraining complete! Best Dice: {best_val_dice:.4f}")
    print(f"Results saved in: {save_dir}/")
    print("\nClass Mapping:")
    print("   0: Background, 1: Walls, 2: Doors, 3: Windows, 4: Floors")
    print("\nClass weights used:")
    print("   Background: 0.5, Walls: 3.0, Doors: 3.5, Windows: 5.0, Floors: 1.0")

    print(
        "Final-test evaluation is a separate frozen-release command: python -m training.confusion"
    )
