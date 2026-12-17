import argparse
import json
import joblib
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import (MODEL_PATH, PREPROCESSOR_PATH, CONFIG_PATH, EPOCHS,
                    BATCH_SIZE, LEARNING_RATE, D_TOKEN, N_HEADS, N_LAYERS, DROPOUT,
                    FEATURE_COLUMNS)
from dataset_loader import load_dataset, prepare_dataset, split_dataset
from model import FTTransformer


def train_model(dataset_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_dataset(dataset_path) if dataset_path else load_dataset()
    X, y, label_encoder = prepare_dataset(df)
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    num_classes = len(label_encoder.classes_)
    model = FTTransformer(input_dim=X_train.shape[1], num_classes=num_classes,
                          d_token=D_TOKEN, n_heads=N_HEADS,
                          n_layers=N_LAYERS, dropout=DROPOUT).to(device)
    counts = np.bincount(y_train, minlength=num_classes)
    weights = len(y_train) / (num_classes * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(TensorDataset(torch.tensor(X_train),
                                      torch.tensor(y_train, dtype=torch.long)),
                        batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{EPOCHS} - loss: {total_loss / max(1, len(loader)):.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32, device=device))
        predictions = logits.argmax(dim=1).cpu().numpy()
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nHeld-out test accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions, labels=np.arange(num_classes),
                                target_names=[str(v) for v in label_encoder.classes_],
                                zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))

    torch.save(model.state_dict(), MODEL_PATH)
    joblib.dump({"scaler": scaler, "label_encoder": label_encoder}, PREPROCESSOR_PATH)
    config = {"input_dim": int(X_train.shape[1]), "num_classes": int(num_classes),
              "feature_columns": FEATURE_COLUMNS,
              "classes": [str(v) for v in label_encoder.classes_],
              "d_token": D_TOKEN, "n_heads": N_HEADS, "n_layers": N_LAYERS,
              "dropout": DROPOUT, "test_accuracy": float(accuracy)}
    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    print(f"Saved trained model: {MODEL_PATH}")
    print("Use only a representative labelled dataset for meaningful performance claims.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the CATIE FT-Transformer model")
    parser.add_argument("--data", default=None, help="Path to a labelled CATIE CSV")
    args = parser.parse_args()
    train_model(args.data)
