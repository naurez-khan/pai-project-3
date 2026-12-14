"""Project 3 Runner: Optuna hyperparameter tuning, PyTorch training, MLflow logging, and test evaluation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage3 import tune_and_train

if __name__ == "__main__":
    tune_and_train(n_trials=12, max_epochs=30)
