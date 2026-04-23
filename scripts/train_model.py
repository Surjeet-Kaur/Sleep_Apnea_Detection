import os
import argparse
import yaml
import numpy as np
import pandas as pd
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    classification_report
)

# =========================
# SEED (Reproducibility)
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# DATASET CLASS : Custom dataset to convert raw numpy data to model-friendly format
# =========================
class SleepDataset(Dataset):
    def __init__(self, X_flow, X_rib, y):
        self.X = np.stack([X_flow, X_rib], axis=1)  # (N, 2, L)
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32)
        )


# =========================
# LOAD DATA
# =========================
def load_all_data(data_dir):
    data = {}

    for file in os.listdir(data_dir):
        if file.endswith(".npz"):
            participant = file.replace(".npz", "")
            d = np.load(os.path.join(data_dir, file))

            data[participant] = {
                "X_flow": d["X_flow"],
                "X_rib": d["X_rib"],
                "y": d["y"]
            }

    return data


# =========================
# MODEL FACTORY
# =========================
def get_model(model_name):
    if model_name == "cnn":
        from models.cnn_model import CNN1D
        return CNN1D()

    elif model_name == "cnn_lstm":
        from models.cnn_lstm_model import CNN_LSTM
        return CNN_LSTM()

    else:
        raise ValueError(f"Invalid model type: {model_name}")


# =========================
# SMOTE HANDLING
# =========================
def apply_smote(Xf, Xr, y):
    print("Applying SMOTE...")

    n_samples, seq_len = Xf.shape

    X_combined = np.concatenate(
        [Xf.reshape(n_samples, -1),
         Xr.reshape(n_samples, -1)],
        axis=1
    )

    sm = SMOTE()
    X_res, y_res = sm.fit_resample(X_combined, y)

    # split back
    split = seq_len
    Xf_res = X_res[:, :split]
    Xr_res = X_res[:, split:]

    return Xf_res, Xr_res, y_res


# =========================
# TRAIN FUNCTION
# =========================
def train_model(config):

    print("Device:", device)

    data = load_all_data(config["data_dir"])
    participants = list(data.keys())

    all_metrics = [] #store result of all folds

    for test_p in participants: # 5 folds: one per participant 

        print(f"\n========== TEST: {test_p} ==========")

        Xf_train, Xr_train, y_train = [], [], []
        Xf_test, Xr_test, y_test = [], [], []

        for p in participants:  # Train-Test Split
            if p == test_p:
                Xf_test = data[p]["X_flow"]
                Xr_test = data[p]["X_rib"]
                y_test = data[p]["y"]
            else:
                Xf_train.append(data[p]["X_flow"])
                Xr_train.append(data[p]["X_rib"])
                y_train.append(data[p]["y"])

        # concatenate
        Xf_train = np.concatenate(Xf_train)
        Xr_train = np.concatenate(Xr_train)
        y_train = np.concatenate(y_train)

        # SMOTE
        if config["use_smote"]:
            Xf_train, Xr_train, y_train = apply_smote(Xf_train, Xr_train, y_train)

        # datasets
        train_ds = SleepDataset(Xf_train, Xr_train, y_train)
        test_ds = SleepDataset(Xf_test, Xr_test, y_test)

        train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=config["batch_size"])

        # model
        model = get_model(config["model"]).to(device)

        # loss
        if config["use_class_weights"]:
            cw = torch.tensor(config["class_weights"]).to(device)
            pos_weight = cw[1] / cw[0]
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

        # =========================
        # TRAINING LOOP
        # =========================
        model.train()

        for epoch in range(config["epochs"]):
            total_loss = 0

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device).unsqueeze(1)

                optimizer.zero_grad()
                outputs = model(X_batch)  # calls forward() method of model internally 

                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            print(f"Epoch {epoch+1}/{config['epochs']} Loss: {total_loss:.4f}")

        # =========================
        # EVALUATION: TESTING LOOP
        # =========================
        model.eval()
        y_true, y_pred = [], []

        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)

                outputs = model(X_batch)
                probs = torch.sigmoid(outputs)
                preds = (probs > config["threshold"]).float()
                
                # Collecting predictions for each batch
                y_true.extend(y_batch.numpy())
                y_pred.extend(preds.cpu().numpy())
        
        # Combining predictions for test participant
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()

        # ==============================
        # METRICS for test participant
        # ==============================
        cm = confusion_matrix(y_true, y_pred)

        if cm.shape == (2, 2):
            TN, FP, FN, TP = cm.ravel()
        else:
            TN = FP = FN = TP = 0

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)

        sensitivity = recall
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
        
        # list of dictionaries
        all_metrics.append({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "sensitivity": sensitivity,
            "specificity": specificity
        })

        print("\nConfusion Matrix:\n", cm)
        print(classification_report(y_true, y_pred, zero_division=0))

    # ==========================================
    # FINAL RESULTS : Average across all 5 folds
    # ==========================================
    print("\n========== FINAL RESULTS ==========")

    for metric in ["accuracy", "precision", "recall", "sensitivity", "specificity"]:
        values = [m[metric] for m in all_metrics]
        print(f"{metric}: {np.mean(values):.4f} ± {np.std(values):.4f}")


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    train_model(config)


if __name__ == "__main__":
    main()