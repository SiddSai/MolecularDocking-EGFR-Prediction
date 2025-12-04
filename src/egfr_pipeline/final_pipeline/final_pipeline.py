from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from egfr_pipeline.data.data import load_clean_data
from egfr_pipeline.models_sklearn.rf_gridsearch import run_rf_grid_search
from egfr_pipeline.models_torch.torch_nn import MLPConfig, train_mlp_classifier
from egfr_pipeline.processing.smiles_to_fingerprint import smiles_to_fingerprint


def train_and_evaluate_rf(X_train, y_train, X_test, y_test):
    # Train RF with grid search and evaluate on test set
    print("\nTraining Random Forest with grid search...")
    grid_search = run_rf_grid_search(X_train, y_train, scoring="roc_auc", cv=3, n_jobs=-1, verbose=2)
    best_rf = grid_search.best_estimator_

    print("Evaluating on test set...")
    y_pred = best_rf.predict(X_test)
    y_proba = best_rf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\nRandom Forest Results:")
    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  ROC-AUC: {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")

    return {"model": "Random Forest", "accuracy": acc, "roc_auc": auc}


def train_and_evaluate_mlp(X_train, y_train, X_test, y_test):
    # Train PyTorch MLP with train/val split and evaluate on test set
    print("\nSplitting training data for MLP...")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    cfg = MLPConfig(hidden_dim=256, batch_size=64, lr=1e-3, epochs=20)
    mlp = train_mlp_classifier(X_tr, y_tr, X_val, y_val, cfg=cfg)

    # Get predictions on test set
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp.eval()
    mlp.to(device)

    print("\nEvaluating MLP on test set...")
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test).float().to(device)
        logits = mlp(X_test_t)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"\nPyTorch MLP Results:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  ROC-AUC: {auc:.4f}")
    print(f"\n{classification_report(y_test, preds)}")

    return {"model": "PyTorch MLP", "accuracy": acc, "roc_auc": auc}


def main():
    print("Loading data...")
    data_path = Path("data/EGFR_ChEMBL_IC50_data.csv")
    df = load_clean_data(data_path)
    print(f"Loaded {len(df)} samples")

    # Prep labels
    le = LabelEncoder()
    y = le.fit_transform(df["Activity Class"].values)

    # Convert SMILES to fingerprints
    print("Converting SMILES to fingerprints...")
    X = smiles_to_fingerprint(df["Smiles"].tolist())
    print(f"Generated {X.shape[1]}-bit fingerprints")

    # Split data
    print("\nSplitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    # Train both models
    rf_results = train_and_evaluate_rf(X_train, y_train, X_test, y_test)
    mlp_results = train_and_evaluate_mlp(X_train, y_train, X_test, y_test)

    # Show comparison
    results = pd.DataFrame([rf_results, mlp_results])
    print("\n" + "="*50)
    print("Final Model Comparison")
    print("="*50)
    print(results.to_string(index=False))

    # Save
    output_path = Path("results/model_comparison.csv")
    output_path.parent.mkdir(exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"\n✓ Saved results to {output_path}")


if __name__ == "__main__":
    main()