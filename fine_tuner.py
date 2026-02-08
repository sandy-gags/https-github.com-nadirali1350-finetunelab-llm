"""
Fine Tuner — simulates the LoRA fine-tuning pipeline with realistic loss curves.
In production this would use Hugging Face Transformers + PEFT.
"""

import json
import time
import math
import random
import numpy as np
from datetime import datetime


def validate_dataset(data: list) -> dict:
    """Validate training data format."""
    if not data:
        return {"valid": False, "error": "Dataset is empty"}

    errors = []
    for i, item in enumerate(data):
        if "instruction" not in item:
            errors.append(f"Row {i}: missing 'instruction' field")
        if "response" not in item:
            errors.append(f"Row {i}: missing 'response' field")

    avg_len = np.mean([len(item.get("response", "")) for item in data]) if data else 0

    return {
        "valid": len(errors) == 0,
        "samples": len(data),
        "errors": errors[:5],
        "avg_response_length": round(avg_len, 1),
        "preview": data[:3] if data else [],
    }


def simulate_training(dataset: list, config: dict) -> dict:
    """
    Simulate a LoRA fine-tuning run with realistic loss curves.
    Returns training metrics including per-epoch loss.
    """
    epochs = config.get("epochs", 3)
    lr = config.get("learning_rate", 2e-4)
    rank = config.get("lora_rank", 8)
    alpha = config.get("lora_alpha", 16)
    batch_size = config.get("batch_size", 4)

    num_samples = len(dataset)
    steps_per_epoch = max(1, num_samples // batch_size)
    total_steps = steps_per_epoch * epochs

    # simulate realistic loss curve (exponential decay with noise)
    initial_loss = 2.5 + random.uniform(-0.3, 0.3)
    final_loss = 0.3 + random.uniform(-0.1, 0.1)
    decay_rate = -math.log(final_loss / initial_loss) / total_steps

    loss_history = []
    for step in range(total_steps):
        # base exponential decay
        loss = initial_loss * math.exp(-decay_rate * step)
        # add noise
        noise = random.gauss(0, 0.05 * loss)
        loss = max(0.1, loss + noise)
        loss_history.append(round(loss, 4))

    # per-epoch summary
    epoch_metrics = []
    for ep in range(epochs):
        start = ep * steps_per_epoch
        end = start + steps_per_epoch
        epoch_losses = loss_history[start:end]
        epoch_metrics.append({
            "epoch": ep + 1,
            "train_loss": round(np.mean(epoch_losses), 4),
            "learning_rate": round(lr * (0.9 ** ep), 6),
        })

    # simulate eval metrics
    accuracy_gain = min(0.3, rank * 0.02 + random.uniform(0.05, 0.15))

    run = {
        "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "timestamp": datetime.now().isoformat(),
        "config": {
            "epochs": epochs,
            "learning_rate": lr,
            "lora_rank": rank,
            "lora_alpha": alpha,
            "batch_size": batch_size,
            "dataset_size": num_samples,
        },
        "metrics": {
            "final_loss": round(loss_history[-1], 4),
            "initial_loss": round(loss_history[0], 4),
            "loss_reduction": round((1 - loss_history[-1] / loss_history[0]) * 100, 1),
            "total_steps": total_steps,
            "trainable_params": f"{rank * 2 * 12}K",  # simplified
            "accuracy_improvement": f"+{round(accuracy_gain * 100, 1)}%",
        },
        "epoch_metrics": epoch_metrics,
        "loss_history": loss_history,
        "status": "completed",
    }

    return run


_runs = []

def save_run(run: dict):
    _runs.insert(0, run)
    if len(_runs) > 20:
        _runs.pop()

def get_runs():
    return _runs
