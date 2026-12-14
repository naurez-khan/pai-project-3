"""Project 3: PyTorch neural network + Optuna hyperparameter tuning + MLflow tracking."""
import copy
import random

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from common import DATA, FEATURES, REPORTS, ROOT, SEED, pair_features, save_json

MODELS = ROOT / "models"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CodePairDataset(Dataset):
    """PyTorch Dataset wrapping scaled pairwise code similarity features and binary labels."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class CodeSimilarityMLP(nn.Module):
    """Feed-forward neural network mapping 6 pairwise code features to a similarity logit."""

    def __init__(self, input_dim: int = 6, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        ]
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (batch_size, 6) -> Output logit shape: (batch_size, 1)
        return self.net(x)


def prepare_splits():
    """Load leakage-free pairs, split train into train/val by problem_id, and fit scaler on train only."""
    train_full = pd.read_csv(DATA / "pairs_train.csv")
    test_df = pd.read_csv(DATA / "pairs_test.csv")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, val_idx = next(splitter.split(train_full, train_full["label"], train_full["group_id"]))

    train_df = train_full.iloc[train_idx].reset_index(drop=True)
    val_df = train_full.iloc[val_idx].reset_index(drop=True)

    train_pids = set(train_df["problem_a"]) | set(train_df["problem_b"])
    val_pids = set(val_df["problem_a"]) | set(val_df["problem_b"])
    test_pids = set(test_df["problem_a"]) | set(test_df["problem_b"])
    assert train_pids.isdisjoint(test_pids), "Train and test problem_ids must not overlap."
    assert val_pids.isdisjoint(test_pids), "Val and test problem_ids must not overlap."

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURES].to_numpy())
    X_val = scaler.transform(val_df[FEATURES].to_numpy())
    X_test = scaler.transform(test_df[FEATURES].to_numpy())

    y_train = train_df["label"].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.float32)

    return {
        "scaler": scaler,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer) -> float:
    """Run one training epoch: zero_grad -> forward -> loss -> backward -> step."""
    model.train()
    total_loss = 0.0
    total_items = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        logits = model(xb).squeeze(1)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(xb)
        total_items += len(xb)
    return total_loss / max(1, total_items)


def evaluate_epoch(model: nn.Module, loader: DataLoader, criterion) -> dict:
    """Evaluate model in eval() mode with torch.no_grad()."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_probs, all_targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb).squeeze(1)
            loss = criterion(logits, yb)
            probs = torch.sigmoid(logits)
            total_loss += float(loss.item()) * len(xb)
            total_items += len(xb)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(yb.cpu().numpy())
    probs_np = np.concatenate(all_probs)
    targets_np = np.concatenate(all_targets).astype(int)
    preds_np = (probs_np >= 0.5).astype(int)
    return {
        "loss": total_loss / max(1, total_items),
        "roc_auc": float(roc_auc_score(targets_np, probs_np)),
        "f1": float(f1_score(targets_np, preds_np, zero_division=0)),
        "accuracy": float(accuracy_score(targets_np, preds_np)),
        "probs": probs_np,
        "targets": targets_np,
        "preds": preds_np,
    }


def _train_trial_model(splits: dict, params: dict, max_epochs: int = 30, patience: int = 5):
    """Train a CodeSimilarityMLP with early stopping and return model + epoch history."""
    set_seed(SEED)
    train_ds = CodePairDataset(splits["X_train"], splits["y_train"])
    val_ds = CodePairDataset(splits["X_val"], splits["y_val"])

    train_loader = DataLoader(train_ds, batch_size=params["batch_size"], shuffle=True, drop_last=len(train_ds) > params["batch_size"])
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    model = CodeSimilarityMLP(
        input_dim=len(FEATURES),
        hidden_dim=params["hidden_dim"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_val_auc = 0.0
    best_epoch = 1
    no_improve = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_metrics = evaluate_epoch(model, val_loader, criterion)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_f1": val_metrics["f1"],
        })
        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            best_val_auc = val_metrics["roc_auc"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    final_val = evaluate_epoch(model, val_loader, criterion)
    return model, history, best_epoch, final_val


def tune_and_train(n_trials: int = 12, max_epochs: int = 30):
    """Tune PyTorch MLP with Optuna, track all runs in MLflow, and evaluate once on held-out test."""
    set_seed(SEED)
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    splits = prepare_splits()
    joblib.dump(splits["scaler"], MODELS / "feature_scaler.joblib")

    tracking_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("code_similarity_pytorch")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best_artifacts = {"val_roc_auc": -1.0}

    def objective(trial: optuna.Trial) -> float:
        params = {
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
            "num_layers": trial.suggest_int("num_layers", 2, 3),
            "dropout": round(trial.suggest_float("dropout", 0.1, 0.4, step=0.05), 2),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        }

        with mlflow.start_run(run_name=f"optuna_trial_{trial.number:02d}"):
            mlflow.log_params(params)
            mlflow.log_param("loss_fn", "BCEWithLogitsLoss")
            mlflow.log_param("optimizer", "AdamW")
            mlflow.log_param("seed", SEED)

            model, history, best_epoch, final_val = _train_trial_model(splits, params, max_epochs=max_epochs)
            for row in history:
                mlflow.log_metric("train_loss", row["train_loss"], step=row["epoch"])
                mlflow.log_metric("val_loss", row["val_loss"], step=row["epoch"])
                mlflow.log_metric("val_roc_auc", row["val_roc_auc"], step=row["epoch"])
                mlflow.log_metric("val_f1", row["val_f1"], step=row["epoch"])

            mlflow.log_metric("best_epoch", best_epoch)
            mlflow.log_metric("best_val_loss", final_val["loss"])
            mlflow.log_metric("best_val_roc_auc", final_val["roc_auc"])
            mlflow.log_metric("best_val_f1", final_val["f1"])

            if final_val["roc_auc"] > best_artifacts["val_roc_auc"]:
                best_artifacts.update({
                    "val_roc_auc": final_val["roc_auc"],
                    "val_f1": final_val["f1"],
                    "val_loss": final_val["loss"],
                    "params": params,
                    "model": model,
                    "history": history,
                    "best_epoch": best_epoch,
                })

            return final_val["roc_auc"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)

    # Save Optuna leaderboard
    trials_rows = []
    for t in study.trials:
        trials_rows.append({
            "trial": t.number,
            "val_roc_auc": t.value,
            **t.params,
        })
    trials_df = pd.DataFrame(trials_rows).sort_values("val_roc_auc", ascending=False).reset_index(drop=True)
    trials_df.to_csv(REPORTS / "optuna_trials.csv", index=False)

    # Evaluate best model ONCE on held-out test set
    best_model = best_artifacts["model"]
    best_params = best_artifacts["params"]
    history = best_artifacts["history"]
    best_epoch = best_artifacts["best_epoch"]

    test_ds = CodePairDataset(splits["X_test"], splits["y_test"])
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()
    test_eval = evaluate_epoch(best_model, test_loader, criterion)

    tn, fp, fn, tp = confusion_matrix(test_eval["targets"], test_eval["preds"]).ravel()
    test_metrics = {
        "test_pairs": int(len(test_ds)),
        "roc_auc": test_eval["roc_auc"],
        "pr_auc": float(average_precision_score(test_eval["targets"], test_eval["probs"])),
        "f1": test_eval["f1"],
        "precision": float(precision_score(test_eval["targets"], test_eval["preds"], zero_division=0)),
        "recall": float(recall_score(test_eval["targets"], test_eval["preds"], zero_division=0)),
        "accuracy": test_eval["accuracy"],
        "test_loss": test_eval["loss"],
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    save_json(REPORTS / "test_metrics.json", test_metrics)

    # Plot 1: Train vs Val Loss Curves (to inspect overfitting & early stopping)
    hist_df = pd.DataFrame(history)
    fig_loss, ax_loss = plt.subplots(figsize=(8, 4.2))
    ax_loss.plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss", color="#015cbf", lw=2.2)
    ax_loss.plot(hist_df["epoch"], hist_df["val_loss"], label="Validation Loss", color="#d97706", lw=2.2)
    ax_loss.axvline(best_epoch, color="#dc2626", linestyle="--", lw=1.4, label=f"Early Stop Checkpoint (Epoch {best_epoch})")
    ax_loss.set_title("PyTorch Training vs. Validation Loss Curve", fontweight="bold", color="#015cbf")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("BCEWithLogitsLoss")
    ax_loss.legend(frameon=True)
    ax_loss.grid(alpha=0.25)
    fig_loss.tight_layout()
    fig_loss.savefig(REPORTS / "loss_curves.png", dpi=160)
    plt.close(fig_loss)

    # Plot 2: Held-out ROC Curve & Confusion Matrix
    fpr, tpr, _ = roc_curve(test_eval["targets"], test_eval["probs"])
    fig_eval, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(fpr, tpr, color="#015cbf", lw=2.2, label=f"PyTorch MLP (AUC = {test_metrics['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", lw=1.2, label="Random (AUC = 0.500)")
    axes[0].set_title("Held-Out Test ROC Curve", fontweight="bold", color="#015cbf")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(alpha=0.25)

    cm = [[tn, fp], [fn, tp]]
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Held-Out Confusion Matrix", fontweight="bold", color="#015cbf")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Diff Problem (0)", "Same Problem (1)"])
    axes[1].set_yticklabels(["Diff Problem (0)", "Same Problem (1)"])
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    max_cm = max(tn, fp, fn, tp, 1)
    for r in range(2):
        for c in range(2):
            val = cm[r][c]
            txt_col = "#ffffff" if val > max_cm * 0.55 else "#0f172a"
            axes[1].text(c, r, f"{val:,}", ha="center", va="center", color=txt_col, fontsize=12, fontweight="bold")
    fig_eval.tight_layout()
    fig_eval.savefig(REPORTS / "pytorch_evaluation.png", dpi=160)
    plt.close(fig_eval)

    # Save local PyTorch checkpoint
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "model_config": {
                "input_dim": len(FEATURES),
                "hidden_dim": best_params["hidden_dim"],
                "num_layers": best_params["num_layers"],
                "dropout": best_params["dropout"],
            },
        },
        MODELS / "pytorch_model.pt",
    )

    # Log best run & PyTorch model artifact to MLflow
    with mlflow.start_run(run_name="best_pytorch_model") as best_run:
        mlflow.log_params(best_params)
        mlflow.log_param("best_epoch", best_epoch)
        mlflow.log_param("n_optuna_trials", n_trials)
        mlflow.log_metric("best_val_roc_auc", best_artifacts["val_roc_auc"])
        mlflow.log_metric("best_val_f1", best_artifacts["val_f1"])
        mlflow.log_metric("best_val_loss", best_artifacts["val_loss"])
        mlflow.log_metric("test_roc_auc", test_metrics["roc_auc"])
        mlflow.log_metric("test_pr_auc", test_metrics["pr_auc"])
        mlflow.log_metric("test_f1", test_metrics["f1"])
        mlflow.log_metric("test_accuracy", test_metrics["accuracy"])
        mlflow.log_artifact(str(REPORTS / "loss_curves.png"))
        mlflow.log_artifact(str(REPORTS / "pytorch_evaluation.png"))
        mlflow.log_artifact(str(REPORTS / "optuna_trials.csv"))
        mlflow.log_artifact(str(MODELS / "feature_scaler.joblib"))
        best_model.eval()
        mlflow.pytorch.log_model(
            best_model,
            name="model",
            input_example=splits["X_test"][:2].astype(np.float32),
        )
        best_run_id = best_run.info.run_id

    best_summary = {
        "architecture": "CodeSimilarityMLP",
        "loss_function": "BCEWithLogitsLoss",
        "optimizer": "AdamW",
        "best_params": best_params,
        "best_epoch": best_epoch,
        "n_trials": n_trials,
        "best_val_roc_auc": float(best_artifacts["val_roc_auc"]),
        "best_val_f1": float(best_artifacts["val_f1"]),
        "best_val_loss": float(best_artifacts["val_loss"]),
        "mlflow_experiment": "code_similarity_pytorch",
        "mlflow_best_run_id": best_run_id,
    }
    save_json(REPORTS / "best_params.json", best_summary)

    # Write plain-English evaluation report
    report = f"""# Project 3: PyTorch Neural Network & MLflow Evaluation Report

## Data Splits, Dataset & Model Architecture
* **Splits (Zero Leakage):** `pairs_train.csv` was split 80/20 by `problem_id` (`GroupShuffleSplit`) into Training ({len(splits['X_train']):,} pairs) and Validation ({len(splits['X_val']):,} pairs), keeping all 100 unseen test problems ({len(splits['X_test']):,} pairs) completely isolated.
* **Scaling:** `StandardScaler` was fit strictly on the training split and applied to validation and test splits.
* **Batch Tensor Shapes:** Each `DataLoader` batch passes inputs of shape `(batch_size, 6)` through `CodeSimilarityMLP` (`Linear -> BatchNorm1d -> ReLU -> Dropout`, repeated for {best_params['num_layers']} hidden blocks) to output logits of shape `(batch_size, 1)`.
* **Loss Function:** `nn.BCEWithLogitsLoss()` combines a Sigmoid activation and binary cross-entropy in one numerically stable operation for binary classification.

## Training Loop & Overfitting Control
* **Training Step:** Each batch executes `optimizer.zero_grad()`, forward pass, `BCEWithLogitsLoss`, `loss.backward()`, and `optimizer.step()`.
* **Validation Step:** Uses `model.eval()` (disabling Dropout and freezing BatchNorm running stats) inside `with torch.no_grad():` to save memory and skip gradient computation.
* **Regularization:** Dropout (`{best_params['dropout']}`), `AdamW` weight decay (`{best_params['weight_decay']:.2e}`), and Early Stopping (restoring weights from best validation epoch **{best_epoch}**) prevent overfitting as seen on `reports/loss_curves.png`.

## Optuna Hyperparameter Tuning & MLflow Tracking
* **Trials:** {n_trials} Optuna trials logged to MLflow experiment `code_similarity_pytorch` (Best MLflow Run ID: `{best_run_id}`).
* **Best Validation ROC-AUC:** {best_artifacts['val_roc_auc']:.4f} (Val F1: {best_artifacts['val_f1']:.4f}).

## Held-Out Test Set Results
* **Test ROC-AUC:** {test_metrics['roc_auc']:.4f}
* **Test PR-AUC:** {test_metrics['pr_auc']:.4f}
* **Test F1-Score:** {test_metrics['f1']:.4f}
* **Test Accuracy:** {test_metrics['accuracy']:.4f}
* **Confusion Matrix:** TN = {tn:,}, FP = {fp:,}, FN = {fn:,}, TP = {tp:,}
"""
    (REPORTS / "pytorch_evaluation.md").write_text(report, encoding="utf-8")
    print(
        f"Best Val ROC-AUC: {best_artifacts['val_roc_auc']:.4f} | "
        f"Test ROC-AUC: {test_metrics['roc_auc']:.4f} | "
        f"Test F1: {test_metrics['f1']:.4f} | MLflow Run: {best_run_id}"
    )


def predict_code_pair(model: nn.Module, scaler: StandardScaler, code_a: str, code_b: str) -> dict:
    """Safely extract 6 static pair features, scale them, and predict similarity with PyTorch."""
    feats = pair_features(code_a, code_b)
    X_df = pd.DataFrame([feats])[FEATURES]
    X_scaled = scaler.transform(X_df.to_numpy())
    try:
        model.eval()
    except NotImplementedError:
        pass
    with torch.no_grad():
        tensor_x = torch.tensor(X_scaled, dtype=torch.float32)
        prob = float(torch.sigmoid(model(tensor_x)).item())
    pred = int(prob >= 0.5)
    return {
        "prediction": pred,
        "same_problem": pred == 1,
        "probability": prob,
        "features": feats,
    }
