"""Command-line interface for training and evaluation."""

import argparse
from pathlib import Path

from leukemia_classifier.config import TrainingConfig
from leukemia_classifier.models import MODEL_NAMES
from leukemia_classifier.train import train_and_evaluate


def _positive_integer(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a binary leukemia image classifier."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Dataset root or directory containing C-NMC_Leukemia (downloads if omitted).",
    )
    parser.add_argument("--model", choices=MODEL_NAMES, default="cnn")
    parser.add_argument("--epochs", type=_positive_integer, default=10)
    parser.add_argument("--batch-size", type=_positive_integer, default=32)
    parser.add_argument("--image-size", type=_positive_integer, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)

    dataset_path = args.dataset_dir
    if dataset_path is None:
        import kagglehub

        dataset_path = Path(
            kagglehub.dataset_download("andrewmvd/leukemia-classification")
        )

    config = TrainingConfig(
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
    )
    metrics = train_and_evaluate(
        dataset_path=dataset_path,
        model_name=args.model,
        output_directory=args.output_dir,
        config=config,
    )
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Artifacts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
