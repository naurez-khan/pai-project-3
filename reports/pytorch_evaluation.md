# Project 3: PyTorch Neural Network & MLflow Evaluation Report

## Data Splits, Dataset & Model Architecture
* **Splits (Zero Leakage):** `pairs_train.csv` was split 80/20 by `problem_id` (`GroupShuffleSplit`) into Training (5,537 pairs) and Validation (1,385 pairs), keeping all 100 unseen test problems (1,800 pairs) completely isolated.
* **Scaling:** `StandardScaler` was fit strictly on the training split and applied to validation and test splits.
* **Batch Tensor Shapes:** Each `DataLoader` batch passes inputs of shape `(batch_size, 6)` through `CodeSimilarityMLP` (`Linear -> BatchNorm1d -> ReLU -> Dropout`, repeated for 3 hidden blocks) to output logits of shape `(batch_size, 1)`.
* **Loss Function:** `nn.BCEWithLogitsLoss()` combines a Sigmoid activation and binary cross-entropy in one numerically stable operation for binary classification.

## Training Loop & Overfitting Control
* **Training Step:** Each batch executes `optimizer.zero_grad()`, forward pass, `BCEWithLogitsLoss`, `loss.backward()`, and `optimizer.step()`.
* **Validation Step:** Uses `model.eval()` (disabling Dropout and freezing BatchNorm running stats) inside `with torch.no_grad():` to save memory and skip gradient computation.
* **Regularization:** Dropout (`0.4`), `AdamW` weight decay (`8.20e-05`), and Early Stopping (restoring weights from best validation epoch **12**) prevent overfitting as seen on `reports/loss_curves.png`.

## Optuna Hyperparameter Tuning & MLflow Tracking
* **Trials:** 12 Optuna trials logged to MLflow experiment `code_similarity_pytorch` (Best MLflow Run ID: `92c52ceafb8646879587c60b5d15555b`).
* **Best Validation ROC-AUC:** 0.9816 (Val F1: 0.9314).

## Held-Out Test Set Results
* **Test ROC-AUC:** 0.9777
* **Test PR-AUC:** 0.9764
* **Test F1-Score:** 0.9215
* **Test Accuracy:** 0.9206
* **Confusion Matrix:** TN = 818, FP = 82, FN = 61, TP = 839
