"""UCL-style one-hidden-layer MLP for FNC-1 Stage 2 reproduction."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.eval.metrics import classification_metrics, confusion_matrix_df
from src.eval.official_scorer import LABELS, fnc_score
from src.models.majority_baseline import (
    append_baseline_results,
    make_baseline_results_row,
    remove_existing_model_rows,
    save_confusion_matrix_csv,
)


DEFAULT_RANDOM_SEED = 42
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}
INDEX_TO_LABEL = {idx: label for idx, label in enumerate(LABELS)}


@dataclass(frozen=True)
class UCLMLPConfig:
    input_dim: int
    hidden_size: int = 100
    learning_rate: float = 0.01
    batch_size: int = 500
    epochs: int = 90
    dropout: float = 0.4
    l2_alpha: float = 1e-5
    seed: int = DEFAULT_RANDOM_SEED
    device: str = "cpu"
    output_layer_dropout: bool = True
    l2_mode: str = "standard"


class UCLMLP(nn.Module):
    """One-hidden-layer MLP with optional output-layer dropout."""

    def __init__(self, config: UCLMLPConfig) -> None:
        super().__init__()
        self.hidden = nn.Linear(config.input_dim, config.hidden_size)
        self.output = nn.Linear(config.hidden_size, len(LABELS))
        self.dropout = nn.Dropout(p=config.dropout)
        self.use_output_layer_dropout = config.output_layer_dropout

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.hidden(features))
        hidden = self.dropout(hidden)
        logits = self.output(hidden)
        if self.use_output_layer_dropout:
            logits = self.dropout(logits)
        return logits


def train_ucl_mlp(
    x_train: np.ndarray,
    y_train: list[str],
    x_eval: np.ndarray,
    config: UCLMLPConfig,
    y_eval: list[str] | None = None,
) -> dict[str, Any]:
    """Train a UCL-style MLP and optionally evaluate on a labeled split."""

    _validate_training_inputs(x_train, y_train, x_eval, y_eval, config)
    _set_random_seed(config.seed)
    device = _resolve_device(config.device)

    train_features = torch.tensor(x_train, dtype=torch.float32)
    train_targets = torch.tensor(_encode_labels(y_train), dtype=torch.long)
    eval_features = torch.tensor(x_eval, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(train_features, train_targets),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )

    model = UCLMLP(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss(reduction="none")

    train_start = time.perf_counter()
    epoch_losses: list[float] = []
    for _ in range(config.epochs):
        model.train()
        total_epoch_loss = 0.0
        total_examples = 0
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

            optimizer.zero_grad()
            logits = model(batch_features)
            per_example_loss = criterion(logits, batch_targets)
            loss = _combine_loss(per_example_loss, model, config)
            loss.backward()
            optimizer.step()

            total_epoch_loss += float(loss.detach().cpu().item())
            total_examples += int(batch_targets.shape[0])

        epoch_losses.append(total_epoch_loss / max(total_examples, 1))
    train_time_seconds = time.perf_counter() - train_start

    predict_start = time.perf_counter()
    eval_logits = predict_ucl_mlp_logits(model, eval_features.numpy(), device=str(device))
    eval_pred_indices = eval_logits.argmax(axis=1).tolist()
    y_pred = _decode_labels(eval_pred_indices)
    predict_time_seconds = time.perf_counter() - predict_start

    result: dict[str, Any] = {
        "model": model,
        "eval_logits": eval_logits,
        "y_pred": y_pred,
        "y_pred_indices": eval_pred_indices,
        "feature_dim": int(x_train.shape[1]),
        "train_time_seconds": float(train_time_seconds),
        "predict_time_seconds": float(predict_time_seconds),
        "train_loss_history": epoch_losses,
        "model_config": asdict(config),
        "device": str(device),
    }

    if y_eval is not None:
        score_result = fnc_score(y_eval, y_pred)
        metrics_result = classification_metrics(y_eval, y_pred)
        confusion_df = confusion_matrix_df(y_eval, y_pred)
        result.update(
            {
                "score": score_result,
                "metrics": metrics_result,
                "confusion_matrix_df": confusion_df,
            }
        )

    return result


@torch.inference_mode()
def predict_ucl_mlp_logits(
    model: UCLMLP,
    x_eval: np.ndarray,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Run forward inference and return logits on CPU."""

    resolved_device = _resolve_device(device)
    model = model.to(resolved_device)
    model.eval()
    eval_tensor = torch.tensor(x_eval, dtype=torch.float32, device=resolved_device)
    logits = model(eval_tensor)
    return logits.detach().cpu().numpy()


def save_ucl_mlp_log(result: dict[str, Any], out_path: str | Path) -> None:
    """Persist a compact training log for later reporting."""

    payload = {
        "feature_dim": result["feature_dim"],
        "train_time_seconds": result["train_time_seconds"],
        "predict_time_seconds": result["predict_time_seconds"],
        "device": result["device"],
        "model_config": result["model_config"],
        "train_loss_history": result["train_loss_history"],
    }
    if "feature_config" in result:
        payload["feature_config"] = result["feature_config"]

    if "score" in result and "metrics" in result:
        per_class = result["metrics"]["per_class"]
        payload.update(
            {
                "official_score": result["score"]["official_score"],
                "max_score": result["score"]["max_score"],
                "relative_score": result["score"]["relative_score"],
                "accuracy": result["metrics"]["accuracy"],
                "macro_f1": result["metrics"]["macro_f1"],
                "weighted_f1": result["metrics"]["weighted_f1"],
                "per_class_f1": {
                    label: per_class[label]["f1"]
                    for label in LABELS
                },
            }
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def persist_ucl_mlp_run(
    *,
    dev_df: pd.DataFrame,
    result: dict[str, Any],
    prediction_path: str | Path,
    confusion_path: str | Path,
    baseline_results_path: str | Path,
    log_path: str | Path,
    model_name: str,
    notes: str,
) -> None:
    """Save all formal artifacts for a UCL-style MLP dev run."""

    from src.eval.official_scorer import save_prediction_csv

    if "score" not in result or "metrics" not in result or "confusion_matrix_df" not in result:
        raise ValueError("persist_ucl_mlp_run requires a labeled evaluation result.")

    save_prediction_csv(dev_df, result["y_pred"], prediction_path)
    save_confusion_matrix_csv(result["confusion_matrix_df"], confusion_path)
    save_ucl_mlp_log(result, log_path)

    remove_existing_model_rows(
        baseline_results_path,
        model_name=model_name,
        split_name="dev",
    )
    row = make_baseline_results_row(
        split_name="dev",
        model_name=model_name,
        evaluation=result,
        notes=notes,
    )
    append_baseline_results(row, baseline_results_path)


def _combine_loss(
    per_example_loss: torch.Tensor,
    model: UCLMLP,
    config: UCLMLPConfig,
) -> torch.Tensor:
    base_loss = per_example_loss.sum()
    l2_penalty = _l2_penalty(model) * config.l2_alpha

    if config.l2_mode == "standard":
        return base_loss + l2_penalty
    if config.l2_mode == "ucl_broadcast":
        batch_size = per_example_loss.shape[0]
        return base_loss + (batch_size * l2_penalty)
    raise ValueError(
        f"Unsupported l2_mode: {config.l2_mode}. "
        "Expected one of: 'standard', 'ucl_broadcast'."
    )


def _l2_penalty(model: UCLMLP) -> torch.Tensor:
    penalties = [
        torch.sum(parameter.pow(2)) / 2.0
        for name, parameter in model.named_parameters()
        if "bias" not in name
    ]
    if not penalties:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    return torch.stack(penalties).sum()


def _validate_training_inputs(
    x_train: np.ndarray,
    y_train: list[str],
    x_eval: np.ndarray,
    y_eval: list[str] | None,
    config: UCLMLPConfig,
) -> None:
    if x_train.ndim != 2:
        raise ValueError(f"x_train must be a 2D array, got shape {x_train.shape}.")
    if x_eval.ndim != 2:
        raise ValueError(f"x_eval must be a 2D array, got shape {x_eval.shape}.")
    if x_train.shape[1] != config.input_dim:
        raise ValueError(
            f"Config input_dim={config.input_dim} does not match x_train.shape[1]={x_train.shape[1]}."
        )
    if x_eval.shape[1] != config.input_dim:
        raise ValueError(
            f"Config input_dim={config.input_dim} does not match x_eval.shape[1]={x_eval.shape[1]}."
        )
    if len(x_train) != len(y_train):
        raise ValueError(f"Training length mismatch: {len(x_train)} features vs {len(y_train)} labels.")
    if y_eval is not None and len(x_eval) != len(y_eval):
        raise ValueError(f"Eval length mismatch: {len(x_eval)} features vs {len(y_eval)} labels.")
    if config.hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {config.hidden_size}.")
    if config.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {config.batch_size}.")
    if config.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {config.epochs}.")
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {config.dropout}.")
    if config.learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive, got {config.learning_rate}.")
    if config.l2_alpha < 0:
        raise ValueError(f"l2_alpha must be non-negative, got {config.l2_alpha}.")
    if config.l2_mode not in {"standard", "ucl_broadcast"}:
        raise ValueError(f"Unsupported l2_mode: {config.l2_mode}.")
    _encode_labels(y_train)
    if y_eval is not None:
        _encode_labels(y_eval)


def _encode_labels(labels: list[str]) -> list[int]:
    try:
        return [LABEL_TO_INDEX[label] for label in labels]
    except KeyError as exc:
        raise ValueError(f"Found invalid FNC label: {exc.args[0]!r}") from exc


def _decode_labels(indices: list[int]) -> list[str]:
    try:
        return [INDEX_TO_LABEL[index] for index in indices]
    except KeyError as exc:
        raise ValueError(f"Found invalid prediction index: {exc.args[0]!r}") from exc


def _resolve_device(device: str) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but torch.cuda.is_available() is False.")
    return resolved


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
