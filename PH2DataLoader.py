# PH2Dataloader.py

import os
import json
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def load_ph2_dataset(
    concept_npy: str,
    concept_names_npy: str,
    class_csv: str,
    img_dir: str,
    require_exists: bool = True,
) -> Tuple[List[Dict[str, Any]], List[str]]:

    concept_data = np.load(concept_npy, allow_pickle=True).item()
    concept_names = np.load(concept_names_npy, allow_pickle=True).tolist()
    class_data = pd.read_csv(class_csv)

    dataset = []
    missing_img = 0
    missing_label = 0

    for img_name, concepts in concept_data.items():
        img_id = os.path.splitext(img_name)[0]

        if not img_id.startswith("IMD"):
            continue

        img_file = os.path.join(img_dir, img_name.replace(".jpg", ".bmp"))

        if require_exists and not os.path.isfile(img_file):
            missing_img += 1
            continue

        row = class_data[class_data["Image_Id"] == img_id]

        if row.empty:
            missing_label += 1
            continue

        y = int(row["Class_Id"].values[0])

        concepts = np.asarray(concepts, dtype=np.float32)

        dataset.append({
            "image_path": img_file,
            "concepts": concepts,
            "class_id": y,
            "image_id": img_id,
        })

    print(f"[PH2] total valid images = {len(dataset)}")
    print(f"[PH2] missing images = {missing_img}")
    print(f"[PH2] missing labels = {missing_label}")
    print(f"[PH2] concepts = {len(concept_names)}")

    if len(dataset) == 0:
        raise RuntimeError("No valid PH2 samples found.")

    return dataset, concept_names


class PH2Dataset(Dataset):
    def __init__(self, items, transform=None):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        img = Image.open(item["image_path"]).convert("RGB")

        if self.transform:
            img = self.transform(img)

        concepts = torch.tensor(item["concepts"], dtype=torch.float32)
        y = torch.tensor(item["class_id"], dtype=torch.long)

        return img, concepts, y


def make_transforms(image_size: int = 224, train: bool = True):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(90),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def build_dataloaders(
    fold_json: str,
    fold: str = "0",
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    return_test: bool = False,
    pin_memory: bool = True,
):

    with open(fold_json, "r") as f:
        cfg = json.load(f)

    all_items, concept_names = load_ph2_dataset(
        concept_npy=cfg["concept_npy"],
        concept_names_npy=cfg["concept_names_npy"],
        class_csv=cfg["class_csv"],
        img_dir=cfg["img_dir"],
        require_exists=True,
    )

    fold = str(fold)
    split = cfg["folds"][fold]

    train_items = [all_items[i] for i in split["train"]]
    val_items = [all_items[i] for i in split["val"]]
    test_items = [all_items[i] for i in split["test"]]

    print(f"[PH2] fold={fold}")
    print(f"[PH2] train={len(train_items)} val={len(val_items)} test={len(test_items)}")
    print(f"[PH2] concepts={len(concept_names)}")

    train_ds = PH2Dataset(train_items, transform=make_transforms(image_size, train=True))
    val_ds = PH2Dataset(val_items, transform=make_transforms(image_size, train=False))
    test_ds = PH2Dataset(test_items, transform=make_transforms(image_size, train=False))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    if return_test:
        return train_loader, val_loader, test_loader

    return train_loader, val_loader