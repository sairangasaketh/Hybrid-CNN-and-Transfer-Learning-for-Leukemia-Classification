import tempfile
import unittest
from pathlib import Path

from leukemia_classifier.data import (
    create_data_generators,
    resolve_dataset_directories,
)


class ResolveDatasetDirectoriesTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.dataset_root = Path(self.temporary_directory.name) / "C-NMC_Leukemia"
        for relative_path in (
            "training_data/fold_0/all",
            "training_data/fold_0/hem",
            "testing_data/all",
            "testing_data/hem",
        ):
            (self.dataset_root / relative_path).mkdir(parents=True)

    def test_resolves_dataset_nested_in_download_directory(self):
        directories = resolve_dataset_directories(self.dataset_root.parent)

        self.assertEqual(directories.root, self.dataset_root)
        self.assertEqual(directories.class_names, ("all", "hem"))
        self.assertEqual(directories.train.name, "fold_0")

    def test_rejects_mismatched_train_and_test_classes(self):
        (self.dataset_root / "testing_data" / "hem").rmdir()

        with self.assertRaisesRegex(ValueError, "matching"):
            resolve_dataset_directories(self.dataset_root)

    def test_reports_missing_dataset_directories(self):
        with self.assertRaisesRegex(FileNotFoundError, "training_data"):
            resolve_dataset_directories(Path(self.temporary_directory.name) / "missing")

    def test_rejects_a_validation_split_without_images(self):
        for relative_path in (
            "training_data/fold_0/all/image.png",
            "training_data/fold_0/hem/image.png",
            "testing_data/all/image.png",
            "testing_data/hem/image.png",
        ):
            (self.dataset_root / relative_path).write_bytes(b"")

        directories = resolve_dataset_directories(self.dataset_root)
        with self.assertRaisesRegex(ValueError, "validation split contains no images"):
            create_data_generators(
                directories,
                image_size=32,
                batch_size=2,
                validation_split=0.2,
                seed=42,
            )


if __name__ == "__main__":
    unittest.main()
