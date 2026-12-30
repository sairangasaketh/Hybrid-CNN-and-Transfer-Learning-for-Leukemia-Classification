"""Dataset path validation and image-generator construction."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class DatasetDirectories:
    root: Path
    train: Path
    test: Path
    class_names: tuple[str, ...]


def resolve_dataset_directories(dataset_path: str | Path) -> DatasetDirectories:
    """Find and validate the training and test folders in a Kaggle dataset."""
    root = Path(dataset_path).expanduser()
    nested_root = root / "C-NMC_Leukemia"
    if nested_root.is_dir() and not (root / "training_data").is_dir():
        root = nested_root

    train_directory = root / "training_data" / "fold_0"
    test_directory = root / "testing_data"
    for directory in (train_directory, test_directory):
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Expected dataset directory was not found: {directory}"
            )

    train_classes = tuple(
        sorted(path.name for path in train_directory.iterdir() if path.is_dir())
    )
    test_classes = tuple(
        sorted(path.name for path in test_directory.iterdir() if path.is_dir())
    )
    if len(train_classes) != 2 or train_classes != test_classes:
        raise ValueError(
            "Expected matching training and testing folders for exactly two "
            f"classes; found training={train_classes}, testing={test_classes}."
        )

    return DatasetDirectories(
        root=root,
        train=train_directory,
        test=test_directory,
        class_names=train_classes,
    )


def create_data_generators(
    directories: DatasetDirectories,
    image_size: int,
    batch_size: int,
    validation_split: float,
    seed: int,
    preprocessing_function: Callable | None = None,
):
    """Create augmented training, clean validation, and ordered test generators."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    common = {
        "preprocessing_function": preprocessing_function,
        "rescale": None if preprocessing_function else 1.0 / 255,
        "validation_split": validation_split,
    }
    train_datagen = ImageDataGenerator(
        **common,
        rotation_range=25,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    validation_datagen = ImageDataGenerator(**common)
    test_datagen = ImageDataGenerator(
        preprocessing_function=preprocessing_function,
        rescale=None if preprocessing_function else 1.0 / 255,
    )
    generator_options = {
        "classes": list(directories.class_names),
        "target_size": (image_size, image_size),
        "batch_size": batch_size,
        "class_mode": "binary",
    }

    train = train_datagen.flow_from_directory(
        str(directories.train),
        subset="training",
        seed=seed,
        shuffle=True,
        **generator_options,
    )
    validation = validation_datagen.flow_from_directory(
        str(directories.train),
        subset="validation",
        seed=seed,
        shuffle=False,
        **generator_options,
    )
    test = test_datagen.flow_from_directory(
        str(directories.test),
        shuffle=False,
        **generator_options,
    )
    for name, generator in (
        ("training", train),
        ("validation", validation),
        ("testing", test),
    ):
        if generator.samples == 0:
            raise ValueError(
                f"The {name} split contains no images. Check the dataset folders "
                "and increase the number of training images per class or adjust "
                "the validation split."
            )
        missing_classes = [
            class_name
            for class_index, class_name in enumerate(directories.class_names)
            if class_index not in generator.classes
        ]
        if missing_classes:
            raise ValueError(
                f"The {name} split contains no images for classes: "
                f"{', '.join(missing_classes)}."
            )
    return train, validation, test
