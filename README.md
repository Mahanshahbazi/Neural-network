# Neural Networks and Deep Learning — Course Projects

Three applied neural-network experiments in Python and TensorFlow/Keras: binary classification, house-price regression, and convolutional image classification. Each project includes its own notebook and course-provided datasets. Original coursework and recorded outputs are preserved separately from the revised evaluation.

## Projects and evaluation status

| Project | Model | Evaluation status |
| --- | --- | --- |
| [01 — Tabular binary classification](projects/01-tabular-binary-classification/binary_classification.ipynb) | Multilayer perceptron | Retrained on the supplied data |
| [02 — House-price regression](projects/02-house-price-regression/house_price_regression.ipynb) | Two dense neural networks | Retrained on the supplied data |
| [03 — Fashion image classification](projects/03-fashion-image-classification/fashion_cnn_comparison.ipynb) | Three convolutional architectures | Revised pipeline smoke-tested; full-data evaluation pending |

## 01 — Tabular binary classification

The course exercise was titled fatty-liver prediction, but the supplied CSV uses diabetes-related features and a binary `Outcome` label of unverified clinical provenance. This project evaluates classification of the provided labels only; it is not a clinical diagnostic model.

The 2,000 raw rows contain 1,256 exact duplicates. The revised pipeline removes duplicate records, uses a stratified 60/20/20 split of 744 usable records, fits imputation and standardization on the training subset only, and uses binary cross-entropy with a sigmoid output and validation-based early stopping.

| Held-out test metric | Revised run |
| --- | ---: |
| Accuracy | 77.85% |
| Balanced accuracy | 71.88% |
| ROC-AUC | 0.839 |
| Class 1 recall | 52.94% |
| Test samples | 149 |

<p align="center">
  <img src="projects/01-tabular-binary-classification/results/binary_results.png" alt="Revised MLP learning curves and test confusion matrix" width="800">
</p>

The historical notebook reported 93.75% accuracy with its original preprocessing and split. The revised score uses a different, deduplicated cohort and a sounder evaluation procedure, so the two scores are not directly comparable. Duplicate records and pre-split imputation were potential sources of optimistic evaluation in the historical experiment.

[Corrected notebook](projects/01-tabular-binary-classification/binary_classification.ipynb) · [Full recorded metrics](projects/01-tabular-binary-classification/results/metrics.json)

## 02 — House-price regression

Two dense neural networks estimate property prices using all 18 input features and a three-feature subset (waterfront, floors, and living area). Both models use a common group-aware split of 21,613 records, keeping repeated property IDs together. Feature imputation and scaling and target scaling are fitted only on training data. Predictions are transformed back to original dataset units before metrics are calculated.

| Held-out test metric | 18 features | 3 features |
| --- | ---: | ---: |
| Global R² | **0.858** | 0.522 |
| MAE | 75,797.70 | 166,895.58 |
| RMSE | 130,794.56 | 239,672.47 |

The test subset contains 4,327 records. MAE and RMSE are in the dataset's original price units. The additional features improve held-out prediction under the same split.

<p align="center">
  <img src="projects/02-house-price-regression/results/regression_results.png" alt="Revised predicted versus actual property prices for both neural regressors" width="820">
</p>

[Corrected notebook](projects/02-house-price-regression/house_price_regression.ipynb) · [Full recorded metrics](projects/02-house-price-regression/results/metrics.json) · [Validation learning curves](projects/02-house-price-regression/results/regression_learning_curves.png)

## 03 — Fashion image classification

The coursework uses 28×28 grayscale images from ten clothing classes (60,000 training and 10,000 test images in the original dataset description). The revised CNN notebook retains the three architectural experiments:

- Four convolutional blocks with max pooling.
- Four convolutional blocks with average pooling.
- Dropout added to the stronger baseline as determined by validation accuracy.

The revised notebook aligns softmax with sparse categorical cross-entropy, uses separate model histories, groups identical images during splitting, excludes exact test-image overlap from training, and selects architectures using validation data rather than test results.

| Historical CNN configuration | Original recorded test accuracy |
| --- | ---: |
| Max pooling | 91.87% |
| Average pooling | 90.23% |
| Max pooling + dropout | 91.74% |

<p align="center">
  <img src="docs/figures/historical-cnn-max-pooling-predictions.png" alt="Historical max-pooling model example clothing predictions" width="510">
</p>
<p align="center"><em>Historical test-set predictions from the original coursework, not the corrected pipeline.</em></p>

The revised three-model pipeline completed a small synthetic smoke test. The complete original training CSV is stored through Git LFS and was not available as a hydrated file in the evaluation environment. Therefore, no corrected full-data CNN accuracy is reported. The historical table is retained for academic context only and must not be interpreted as a validated result of the revised architecture.

[Corrected notebook](projects/03-fashion-image-classification/fashion_cnn_comparison.ipynb) · [Historical notebook](archive/original-notebooks/03-fashion-cnn-comparison.ipynb) · [Historical max-pooling curves](docs/figures/historical-cnn-max-pooling-learning-curves.png)

## Repository structure

```text
projects/
├── 01-tabular-binary-classification/
│   ├── binary_classification.ipynb
│   ├── kaggle_fatty_liver.csv
│   └── results/
├── 02-house-price-regression/
│   ├── house_price_regression.ipynb
│   ├── data.csv
│   └── results/
└── 03-fashion-image-classification/
    ├── fashion_cnn_comparison.ipynb
    ├── train_data.csv
    └── test_data.csv
docs/
├── course-project-brief.pdf
├── figures/
└── reproducibility.md
archive/
├── original-notebooks/
└── projects.rar
requirements.txt
.gitattributes
.gitignore
```

## Getting started

Install Git LFS before cloning, since the fashion training CSV is tracked as a large-file object.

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

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Start JupyterLab from the relevant project directory (for example):

```bash
cd projects/03-fashion-image-classification
jupyter lab
```

Run the notebook cells in order. New runs write metrics and figures to `run_outputs/` by default, keeping the recorded results in `results/` intact. The binary and regression metrics and figures in this repository were produced using the corresponding corrected cell code.

See the [reproducibility notes](docs/reproducibility.md) for run configuration, remaining limitations, and historical context.

## Academic context and rights

The [original course project brief](docs/course-project-brief.pdf) and the [original notebooks](archive/original-notebooks/) are preserved as educational records, including course-provided starter material. The original course materials and third-party datasets remain subject to their respective authors' and providers' rights; no additional license is asserted. Dataset redistribution terms and the clinical provenance of the binary target have not been independently established.
