import unittest

from leukemia_classifier.models import build_model


class BuildModelTests(unittest.TestCase):
    def test_cnn_is_compiled_for_binary_classification(self):
        model, preprocessing_function = build_model("cnn", image_size=64)

        self.assertEqual(model.output_shape, (None, 1))
        self.assertEqual(model.layers[-1].activation.__name__, "sigmoid")
        self.assertEqual(model.loss, "binary_crossentropy")
        self.assertIsNone(preprocessing_function)

    def test_unknown_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            build_model("not-a-model")


if __name__ == "__main__":
    unittest.main()
