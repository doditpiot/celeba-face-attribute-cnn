# CelebA Face Attribute CNN

**Author:** HAMAILI Ahmed-IMAD

This repository contains a PyTorch computer vision project based on a reduced CelebA dataset. The goal is to train a small Convolutional Neural Network to classify the CelebA `Male` attribute from aligned face images.

The project keeps the original notebook and also provides a cleaner GitHub structure with reusable scripts, generated charts, notebook output captures and clear documentation.

> This is an educational image classification project. It should not be used as a real-world identity, gender or demographic inference system.

## Project overview

The full pipeline is:

1. Load the reduced CelebA ZIP archive.
2. Read the CelebA attribute CSV file.
3. Split the dataset using the `Eval` column.
4. Convert the `Male` attribute into two ImageFolder classes.
5. Train a compact CNN on 64x64 RGB face images.
6. Evaluate the model on the validation/test split.
7. Display sample predictions and run prediction on a single image.

![Project workflow with results](docs/figures/workflow-with-results.png)

The repository is organized so the notebook remains available, but the main logic is also separated into Python files that are easier to read, reuse and version with Git.

## Dataset

The original notebook expects this archive:

```txt
img_align_celeba_small.zip
```

Expected content after extraction:

```txt
img_align_celeba_small/
├── img_align_celeba_small/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── ...
└── list_attr_celeba_small.csv
```

The CSV file must contain at least these columns:

```txt
image_id
Male
Eval
```

The original convention is:

```txt
Male = 1   -> male attribute
Male = -1  -> not male attribute
Eval = 0   -> training split
Eval = 1   -> validation/test split
```

The dataset is not committed to GitHub because image datasets can be large and may have their own redistribution rules.

## Dataset preparation

The notebook first reads the attribute table and builds a class-balanced view of the training data.

![Notebook class samples](docs/screenshots/notebook-class-samples.png)

The reduced dataset used in the notebook contains:

```txt
Training images: 49,999
Male attribute: 20,945
Not male attribute: 29,054
```

![Class distribution](docs/figures/class-distribution.png)

The preparation step converts the CelebA attribute CSV into a PyTorch `ImageFolder` layout:

![Dataset preparation](docs/figures/dataset-preparation.png)

Generated folder structure:

```txt
data/processed/
├── train/
│   ├── male_attribute/
│   └── not_male_attribute/
└── test/
    ├── male_attribute/
    └── not_male_attribute/
```

Prepare the dataset:

```bash
python scripts/prepare_dataset.py --zip img_align_celeba_small.zip
```

## Model architecture

The model is intentionally simple. It is not a large production model; it is a readable CNN for learning the full computer vision workflow.

Architecture:

```txt
Input image: 3 x 64 x 64
Conv2D 3x3, 32 filters + ReLU + MaxPool
Conv2D 3x3, 64 filters + ReLU + MaxPool
Conv2D 3x3, 128 filters + ReLU + MaxPool
Flatten
Dense 256 + ReLU
Dropout 0.5
Dense 2 classes
```

![Simple CNN architecture](docs/figures/simple-cnn-architecture.png)

## Training results from the notebook

The original notebook was trained for 10 epochs.

Training loss decreased steadily:

![Training loss curve](docs/figures/training-loss-curve.png)

Training accuracy increased across epochs and the final validation accuracy was **96.43%**:

![Training accuracy curve](docs/figures/training-accuracy-curve.png)

Final reported accuracy summary:

![Final accuracy summary](docs/figures/final-accuracy-summary.png)

The extracted notebook metrics are also saved as CSV files:

```txt
results/training_metrics_from_notebook.csv
results/validation_summary.csv
```

## Visual prediction results

The notebook displays random validation predictions to visually inspect whether the model learned useful patterns.

![Random prediction grid](docs/screenshots/notebook-random-predictions.png)

The notebook also includes a single-image prediction example:

![Single image prediction](docs/screenshots/notebook-single-image-prediction.png)

Some original notebook labels are in French because the first version of the experiment used `Homme` and `Femme` for display. The cleaned repository uses the safer dataset-oriented class names:

```txt
male_attribute
not_male_attribute
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the project

### 1. Prepare the dataset

```bash
python scripts/prepare_dataset.py --zip img_align_celeba_small.zip
```

### 2. Train the CNN

```bash
python scripts/train.py --data-dir data/processed --epochs 10 --batch-size 64
```

Example output format:

```txt
Epoch 01/10 | loss=0.1365 | train_acc=94.71% | test_acc=96.43%
Epoch 02/10 | loss=0.1032 | train_acc=96.04% | test_acc=96.43%
...
```

The trained model is saved by default to:

```txt
models/simple_cnn.pt
```

Model files are ignored by Git because they are generated artifacts.

### 3. Predict one image

```bash
python scripts/predict_image.py --model models/simple_cnn.pt --image path/to/image.jpg
```

Output example:

```txt
Prediction: male_attribute
Confidence: 0.8421
```

## Notebook

The original Colab notebook is kept here:

```txt
notebooks/celeba_face_attribute_cnn.ipynb
```

It contains the initial workflow:

- ZIP upload
- dataset extraction
- train/test split creation
- PyTorch dataloaders
- CNN definition
- training loop
- validation accuracy
- random visual predictions
- single-image prediction

## Repository structure

```txt
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── celeba_face_attribute_cnn.ipynb
├── src/
│   ├── data.py
│   └── model.py
├── scripts/
│   ├── prepare_dataset.py
│   ├── train.py
│   └── predict_image.py
├── docs/
│   ├── limitations.md
│   ├── github-setup.md
│   ├── figures/
│   │   ├── workflow-with-results.png
│   │   ├── class-distribution.png
│   │   ├── training-loss-curve.png
│   │   ├── training-accuracy-curve.png
│   │   ├── final-accuracy-summary.png
│   │   ├── project-workflow.png
│   │   ├── dataset-preparation.png
│   │   └── simple-cnn-architecture.png
│   └── screenshots/
│       ├── notebook-class-samples.png
│       ├── notebook-random-predictions.png
│       └── notebook-single-image-prediction.png
└── results/
    ├── README.md
    ├── training_metrics_from_notebook.csv
    └── validation_summary.csv
```

## Responsible use and limitations

This repository uses the CelebA `Male` attribute because it was the available label in the dataset used for the exercise. The model is useful for learning a CNN workflow, but it should not be used to make decisions about real people.

The model can be affected by:

- dataset bias
- image quality
- lighting conditions
- face alignment
- limited class definition
- the fact that the label is a dataset attribute, not a reliable identity or demographic truth

More details are available in:

```txt
docs/limitations.md
```

## GitHub description

```txt
PyTorch CNN project for CelebA Male-attribute classification with dataset preparation, training curves, notebook output captures, prediction examples and reusable scripts.
```

## Suggested GitHub topics

```txt
python
pytorch
computer-vision
cnn
image-classification
celeba
deep-learning
torchvision
machine-learning
```
