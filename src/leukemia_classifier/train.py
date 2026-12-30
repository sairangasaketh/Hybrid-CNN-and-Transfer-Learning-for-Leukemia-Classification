"""End-to-end training workflow."""

from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping

from leukemia_classifier.config import TrainingConfig
from leukemia_classifier.data import (
    create_data_generators,
    resolve_dataset_directories,
)
from leukemia_classifier.evaluation import evaluate_model, save_training_history
from leukemia_classifier.models import build_model


def train_and_evaluate(
    dataset_path: str | Path,
    model_name: str,
    output_directory: str | Path,
    config: TrainingConfig,
) -> dict:
    """Train a classifier, save its artifacts, and evaluate the held-out test set."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    directories = resolve_dataset_directories(dataset_path)
    model, preprocessing_function = build_model(
        model_name=model_name,
        image_size=config.image_size,
        learning_rate=config.learning_rate,
    )
    train_generator, validation_generator, test_generator = create_data_generators(
        directories=directories,
        image_size=config.image_size,
        batch_size=config.batch_size,
        validation_split=config.validation_split,
        seed=config.seed,
        preprocessing_function=preprocessing_function,
    )
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=config.epochs,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            )
        ],
    )

    model.save(output_directory / "model.keras")
    save_training_history(history, output_directory / "training_history.png")
    return evaluate_model(model, test_generator, output_directory)
