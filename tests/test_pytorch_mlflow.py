"""Tests for Project 3 PyTorch Dataset, MLP shapes, Optuna tuning, MLflow logging, and inference."""
import json
import os
import sys
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import FEATURES
from stage3 import CodePairDataset, CodeSimilarityMLP, predict_code_pair, tune_and_train


def test_dataset_and_mlp_tensor_shapes():
    X = np.random.randn(16, 6).astype(np.float32)
    y = np.random.randint(0, 2, size=16).astype(np.float32)
    ds = CodePairDataset(X, y)
    assert len(ds) == 16
    x0, y0 = ds[0]
    assert x0.shape == (6,)
    assert y0.shape == ()

    model = CodeSimilarityMLP(input_dim=6, hidden_dim=32, num_layers=2, dropout=0.1)
    model.eval()
    batch = torch.randn(4, 6)
    out = model(batch)
    assert out.shape == (4, 1)


def test_predict_code_pair_rejects_invalid_syntax():
    model = CodeSimilarityMLP(input_dim=6, hidden_dim=16, num_layers=2, dropout=0.0)
    scaler = StandardScaler().fit(np.random.rand(10, 6))

    with pytest.raises(SyntaxError):
        predict_code_pair(model, scaler, "def broken(:", "x = 1\n")

    res = predict_code_pair(
        model,
        scaler,
        "raise RuntimeError('must never execute')\n",
        "raise RuntimeError('must never execute')\n",
    )
    assert res["prediction"] in (0, 1)
    assert 0.0 <= res["probability"] <= 1.0
    assert set(res["features"]) == set(FEATURES)


def test_optuna_mlflow_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    def make_pairs(n_problems: int, start_pid: int) -> pd.DataFrame:
        rows = []
        for pid in range(start_pid, start_pid + n_problems):
            for _ in range(3):
                rows.append({
                    "solution_a": f"s_{pid}_0",
                    "solution_b": f"s_{pid}_1",
                    "problem_a": pid,
                    "problem_b": pid,
                    "group_id": pid,
                    "label": 1,
                    "token_jaccard": float(rng.uniform(0.6, 0.95)),
                    "shingle_jaccard": float(rng.uniform(0.5, 0.9)),
                    "ast_cosine": float(rng.uniform(0.8, 1.0)),
                    "line_ratio": float(rng.uniform(0.7, 1.0)),
                    "token_ratio": float(rng.uniform(0.7, 1.0)),
                    "node_ratio": float(rng.uniform(0.7, 1.0)),
                })
                rows.append({
                    "solution_a": f"s_{pid}_0",
                    "solution_b": f"s_{pid + 100}_1",
                    "problem_a": pid,
                    "problem_b": pid + 100,
                    "group_id": pid,
                    "label": 0,
                    "token_jaccard": float(rng.uniform(0.05, 0.3)),
                    "shingle_jaccard": float(rng.uniform(0.0, 0.2)),
                    "ast_cosine": float(rng.uniform(0.2, 0.6)),
                    "line_ratio": float(rng.uniform(0.2, 0.6)),
                    "token_ratio": float(rng.uniform(0.2, 0.6)),
                    "node_ratio": float(rng.uniform(0.2, 0.6)),
                })
        return pd.DataFrame(rows)

    make_pairs(20, 0).to_csv(data_dir / "pairs_train.csv", index=False)
    make_pairs(6, 500).to_csv(data_dir / "pairs_test.csv", index=False)

    import common
    import stage3
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "DATA", data_dir)
    monkeypatch.setattr(common, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(stage3, "ROOT", tmp_path)
    monkeypatch.setattr(stage3, "DATA", data_dir)
    monkeypatch.setattr(stage3, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(stage3, "MODELS", tmp_path / "models")

    tune_and_train(n_trials=2, max_epochs=4)

    assert (tmp_path / "models" / "pytorch_model.pt").exists()
    assert (tmp_path / "models" / "feature_scaler.joblib").exists()
    assert (tmp_path / "reports" / "loss_curves.png").exists()
    assert (tmp_path / "reports" / "pytorch_evaluation.png").exists()
    assert (tmp_path / "reports" / "optuna_trials.csv").exists()
    assert (tmp_path / "reports" / "pytorch_evaluation.md").exists()

    best_info = json.loads((tmp_path / "reports" / "best_params.json").read_text(encoding="utf-8"))
    test_metrics = json.loads((tmp_path / "reports" / "test_metrics.json").read_text(encoding="utf-8"))
    assert 0.0 <= test_metrics["roc_auc"] <= 1.0

    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    loaded_model = mlflow.pytorch.load_model(f"runs:/{best_info['mlflow_best_run_id']}/model")
    with torch.no_grad():
        logits = loaded_model(torch.randn(2, 6))
    assert logits.shape == (2, 1)
