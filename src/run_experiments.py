import os
import gc
import time
import random
import platform
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from models import MLP, SmallCNN, MediumCNN, DeepCNN, count_parameters
from metrics import run_with_profiling

# --- DRY-RUN (HIZLI TEST) AYARLARI ---
SEEDS = [42]                    # Gerçek deney: [42, 101, 202, 303, 404]
DATA_FRACTIONS = [0.2]          # Gerçek deney: [0.2, 0.4, 0.6, 0.8, 1.0]
EPOCHS = 2                      # Gerçek deney: 10
BATCH_SIZE = 128
LR = 0.001

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_cifar10():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    return train_set, test_set

def train_model(model, train_loader, criterion, optimizer, epochs, device):
    model.train()
    for _ in range(epochs):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hw_name", type=str, default=platform.node(), help="Donanım etiketi")
    args = parser.parse_args()

    hw_name = args.hw_name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = os.path.join("results", hw_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"=== Deney Başlıyor | Donanım: {hw_name} | Cihaz: {device} ===")

    train_full, test_set = get_cifar10()
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    
    model_classes = {
        "MLP": MLP,
        "SmallCNN": SmallCNN,
        "MediumCNN": MediumCNN,
        "DeepCNN": DeepCNN
    }
    
    records = []

    for frac in DATA_FRACTIONS:
        num_samples = int(len(train_full) * frac)
        for model_name, model_cls in model_classes.items():
            for run_idx, seed in enumerate(SEEDS, start=1):
                set_seed(seed)
                indices = np.random.permutation(len(train_full))[:num_samples]
                train_subset = Subset(train_full, indices)
                train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
                
                model = model_cls().to(device)
                params = count_parameters(model)
                criterion = nn.CrossEntropyLoss()
                optimizer = optim.Adam(model.parameters(), lr=LR)
                
                print(f"[Frac: {int(frac*100)}%] {model_name} | Run {run_idx}/{len(SEEDS)} (Seed: {seed})")
                
                _, train_stats = run_with_profiling(
                    lambda: train_model(model, train_loader, criterion, optimizer, EPOCHS, device),
                    project_name=f"{hw_name}_{model_name}_train",
                    output_dir=os.path.join(output_dir, "codecarbon")
                )
                
                (y_true, y_pred), inf_stats = run_with_profiling(
                    lambda: evaluate_model(model, test_loader, device),
                    project_name=f"{hw_name}_{model_name}_inference",
                    output_dir=os.path.join(output_dir, "codecarbon")
                )
                
                acc = accuracy_score(y_true, y_pred)
                prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
                
                records.append({
                    "hardware": hw_name,
                    "device": str(device),
                    "model": model_name,
                    "parameters": params,
                    "data_fraction": frac,
                    "train_samples": num_samples,
                    "run": run_idx,
                    "seed": seed,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "f1_score": f1,
                    "train_time_sec": train_stats["time_sec"],
                    "train_peak_ram_mb": train_stats["peak_ram_mb"],
                    "train_peak_vram_mb": train_stats["peak_vram_mb"],
                    "train_energy_joules": train_stats["energy_joules"],
                    "inf_time_sec": inf_stats["time_sec"],
                    "inf_peak_ram_mb": inf_stats["peak_ram_mb"],
                    "inf_peak_vram_mb": inf_stats["peak_vram_mb"],
                    "inf_energy_joules": inf_stats["energy_joules"]
                })
                
                del model, optimizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                time.sleep(5)
                
                pd.DataFrame(records).to_csv(os.path.join(output_dir, "raw_experiments.csv"), index=False)

    df = pd.DataFrame(records)
    summary = df.groupby(["hardware", "device", "model", "parameters", "data_fraction", "train_samples"]).agg(
        acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
        f1_mean=("f1_score", "mean"), f1_std=("f1_score", "std"),
        train_time_mean=("train_time_sec", "mean"), train_time_std=("train_time_sec", "std"),
        train_ram_mean=("train_peak_ram_mb", "mean"), train_ram_std=("train_peak_ram_mb", "std"),
        train_vram_mean=("train_peak_vram_mb", "mean"), train_vram_std=("train_peak_vram_mb", "std"),
        train_energy_mean=("train_energy_joules", "mean"), train_energy_std=("train_energy_joules", "std"),
        inf_time_mean=("inf_time_sec", "mean"), inf_time_std=("inf_time_sec", "std"),
        inf_energy_mean=("inf_energy_joules", "mean"), inf_energy_std=("inf_energy_joules", "std")
    ).reset_index()
    
    summary.to_csv(os.path.join(output_dir, "summary_mean_std.csv"), index=False)
    print(f"Tamamlandı! Çıktılar '{output_dir}/' klasörüne kaydedildi.")

if __name__ == "__main__":
    main()