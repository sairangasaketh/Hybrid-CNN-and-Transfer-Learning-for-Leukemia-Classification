"""Evaluation metrics and training visualizations."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(model, test_generator, output_directory: Path) -> dict:
    """Evaluate a model and save its class report and confusion-matrix plot."""
    probabilities = model.predict(test_generator, verbose=0).reshape(-1)
    predicted_classes = (probabilities >= 0.5).astype(int)
    true_classes = test_generator.classes
    labels = list(test_generator.class_indices.keys())
    matrix = confusion_matrix(true_classes, predicted_classes, labels=[0, 1])
    report = classification_report(
        true_classes,
        predicted_classes,
        labels=[0, 1],
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    loss, accuracy = model.evaluate(test_generator, verbose=0)
    metrics = {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "class_indices": test_generator.class_indices,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }

    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    figure, axis = plt.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="Actual",
        title="Test confusion matrix",
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output_directory / "confusion_matrix.png", dpi=150)
    plt.close(figure)
    return metrics


def save_training_history(history, output_path: Path) -> None:
    """Save training and validation accuracy/loss curves."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ("accuracy", "loss")):
        axis.plot(history.history[metric], label=f"Training {metric}")
        axis.plot(history.history[f"val_{metric}"], label=f"Validation {metric}")
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
