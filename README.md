# Leukemia Image Classifier

A TensorFlow project that classifies microscopic blood-cell images as **ALL** (Acute Lymphoblastic Leukemia) or **HEM** (Hematogones / Healthy) using the C-NMC dataset. It compares a custom CNN against four pretrained models (`VGG16`, `MobileNetV2`, `ResNet50`, and `Xception`).

## Project Structure

    leukemia-image-classifier/
    ├── pyproject.toml
    ├── Conference1_code.ipynb
    ├── src/
    │   └── leukemia_classifier/
    └── tests/
        ├── test_data.py
        └── test_models.py

## Dataset

This project uses the [C-NMC Leukemia dataset on Kaggle](https://kaggle.com). The image files are not included in this repo. On your first run, `kagglehub` downloads the dataset automatically, or you can point to a local folder using `--dataset-dir`:

    C-NMC_Leukemia/
    ├── training_data/
    │   └── fold_0/
    │       ├── all/
    │       └── hem/
    └── testing_data/
        ├── all/
        └── hem/

## Setup

    python -m venv venv
    # Windows: venv\Scripts\activate
    # Mac/Linux: source venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -e .

## How to Run

Download the dataset automatically and start training:

    leukemia-classifier --model resnet50 --epochs 10

Or run using a dataset folder already on your computer:

    leukemia-classifier --dataset-dir ./data --model mobilenetv2 --epochs 10

**Model options:** `cnn`, `vgg16`, `mobilenetv2`, `resnet50`, `xception`

Training uses a fixed 80/20 train/validation split from `fold_0` and keeps the test set separate for final evaluation. Your saved model, metrics (`metrics.json`), training plots, and confusion matrix are saved inside the `outputs/` folder. Run `leukemia-classifier --help` to see all available flags.

### Notebook & Tests

* **Notebook:** Open [`Conference1_code.ipynb`](Conference1_code.ipynb) for a step-by-step interactive walkthrough after running `pip install -e .`.
* **Tests:** Run `pytest -v` to verify the data pipeline and model setup.