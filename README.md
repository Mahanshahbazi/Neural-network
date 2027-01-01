# Neural Networks and Deep Learning — Course Projects

A collection of three applied neural-network coursework projects covering tabular binary classification, house-price regression, and convolutional image classification. The notebooks combine data exploration, preprocessing, model development, training, performance evaluation, and visualization using Python and TensorFlow/Keras.

The [original course project brief](docs/course-project-brief.pdf) provides the assignment requirements. The notebooks contain the course exercises, starter material, implementations, and recorded outputs.

## Projects

| Project | Model | Dataset | Notebook |
| --- | --- | --- | --- |
| 01 — Tabular binary classification | Multilayer perceptron (MLP) | 2,000 records, 8 input features | [Open notebook](projects/01-tabular-binary-classification/binary_classification.ipynb) |
| 02 — House-price regression | Dense neural networks | 21,613 property records | [Open notebook](projects/02-house-price-regression/house_price_regression.ipynb) |
| 03 — Fashion image classification | Convolutional neural networks (CNNs) | 70,000 labeled 28×28 grayscale images | [Open notebook](projects/03-fashion-image-classification/fashion_cnn_comparison.ipynb) |

## 01 — Tabular binary classification

The course brief describes the exercise as fatty-liver prediction. The supplied CSV contains diabetes-related tabular features and a binary `Outcome` column; the clinical identity and provenance of that outcome have not been independently established. The task is therefore presented here as a binary classification exercise, not a medical diagnostic model.

- Exploration and missing-value handling for selected zero-valued measurements.
- Train/validation/test splitting and feature standardization.
- MLP with 32 and 16 ReLU units, batch normalization, and a sigmoid output.
- Adam optimization, mean squared error loss, and classification evaluation.

**Archived test results (400 records):** 93.75% accuracy (375 correct out of 400). The notebook reports a rounded accuracy of 0.94.

| Actual label | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 | 248 | 5 |
| 1 | 20 | 127 |

These are classification results for the supplied labels only. The pre-split imputation procedure introduces a potential evaluation leakage issue. No clinical validation is claimed.

## 02 — House-price regression

Two dense neural networks estimate property prices from standardized features, with an additional reduced-feature experiment using waterfront status, number of floors, and living area.

| Feature set | Hidden layers | Recorded test MSE | Recorded test R² metric |
| --- | --- | ---: | ---: |
| 18 features | 64 → 32 → 16 | 0.090 | 0.862 |
| 3 features | 64 → 16 → 16 | 0.616 | 0.369 |

Both models use ReLU hidden layers, batch normalization, a linear output, Adam, and MSE loss. The notebook includes loss curves, prediction plots, and a residual distribution.

The MSE values are on the standardized target scale, not currency units. The archived notebook fits input scalers separately on validation and test subsets; the custom R² metric is also batch-based. These results are retained as coursework outputs, not as independently validated out-of-sample estimates.

## 03 — Fashion image classification

The clothing dataset contains 60,000 training and 10,000 test images across 10 classes. The training set is further split into 48,000 training and 12,000 validation samples. Pixel values are normalized and reshaped to 28×28×1.

Three convolutional architectures are compared using four convolution/pooling blocks and dense classification layers.

| CNN configuration | Recorded test accuracy |
| --- | ---: |
| Max pooling | **91.87%** |
| Average pooling | 90.23% |
| Max pooling + dropout (0.5) | 91.74% |

The max-pooling model achieved the highest recorded test accuracy in these runs; dropout did not improve that score in this particular comparison.

<p align="center">
  <img src="docs/figures/cnn-max-pooling-learning-curves.png" alt="Original training and validation learning curves for the max-pooling CNN" width="790">
</p>
<p align="center"><em>Recorded training and validation curves, max-pooling CNN.</em></p>

<p align="center">
  <img src="docs/figures/cnn-max-pooling-predictions.png" alt="Nine clothing images showing predicted and actual labels" width="510">
</p>
<p align="center"><em>Example test-set predictions from the max-pooling model.</em></p>

The notebook contains several reproducibility limitations, including a softmax/logits loss-configuration mismatch and a reused history variable in the average-pooling plot. See the [reproducibility notes](docs/reproducibility.md) before interpreting or rerunning the experiments.

## Repository structure

```text
projects/
├── 01-tabular-binary-classification/
├── 02-house-price-regression/
└── 03-fashion-image-classification/
docs/
├── course-project-brief.pdf
├── figures/
└── reproducibility.md
archive/
└── projects.rar
requirements.txt
.gitattributes
.gitignore
```

Each project directory contains its notebook and associated datasets. Notebook outputs are retained as originally recorded. The archive is preserved because its contents have not been independently compared against the extracted files.

## Getting started

Install Git LFS before cloning, since the fashion training CSV is stored as a large-file object.

```bash
git lfs install
git clone https://github.com/Mahanshahbazi/Neural-network.git
cd Neural-network
git lfs pull
python -m venv .venv
```

Activate the environment on Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install the suggested dependencies:

```bash
python -m pip install -r requirements.txt
```

Start JupyterLab from the relevant project directory so that its relative CSV paths resolve correctly:

```bash
cd projects/03-fashion-image-classification
jupyter lab
```

The same procedure applies to the other two project directories. Review the [reproducibility notes](docs/reproducibility.md) for known issues and dependency constraints.

## Technologies

Python · TensorFlow · Keras · NumPy · pandas · scikit-learn · Matplotlib · Seaborn · Jupyter

## Academic context and data

This repository preserves the coursework as an educational record, including the original assignment brief, notebooks, datasets, and saved results. The original course materials and third-party datasets remain subject to their respective authors' and providers' rights; no additional license is asserted. Dataset redistribution terms and the exact source of the tabular outcome labels have not been independently verified.
