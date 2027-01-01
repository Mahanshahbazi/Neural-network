# Reproducibility and evaluation

## Revised runs

The binary-classification and house-price-regression corrected notebook cells were executed as Python scripts in a CPU environment against the original tracked CSV data. Both runs completed; the corresponding results directories contain generated JSON metrics and figures. The notebook copies contain clean executable cells rather than stale saved outputs.

The run environment used Python 3.12.16, TensorFlow CPU 2.18.1, Keras 3.16.0, NumPy 2.0.2, pandas 2.2.3, scikit-learn 1.8.0 and Matplotlib 3.10.8. Thread counts were limited to 2 for binary classification and 3 intra-op / 2 inter-op for regression. Random seeds and deterministic TensorFlow operations are configured; exact numerical reproducibility can still vary with hardware and package builds.

Both source CSVs were verified against their Git blob identifiers:

| Input | Git blob SHA |
| --- | --- |
| Binary classification CSV | `a4c9c3ae396df44ceafa5a905e97f0c213a4cca0` |
| House-price regression CSV | `fe2f408e99fe5c91197299540cb293777b3d0cf6` |

### Binary classification

The 2,000 source rows contain 1,256 exact duplicates. The revised run removed them, checked for conflicting labels and remaining identical feature vectors, and split the 744 usable rows into 446 training, 149 validation and 149 test observations. The imputer and scaler were fitted on training data only. The model uses a sigmoid output, binary cross-entropy, a fixed 0.5 threshold and validation-based early stopping. The test data were not used to fit the model or preprocessing.

The original 93.75% test accuracy is not directly comparable with the revised 77.85% result because the cohort and split changed. The target's medical meaning remains unverified; the model is only an educational classifier.

### House-price regression

The revised run preserves the 18-feature and three-feature model comparison but uses a shared group-aware split to keep repeated property IDs in the same subset. It fits one training-only feature preprocessor and one separate training-only target scaler per model; estimates are inverse-transformed before calculation of dataset-wide R², MAE and RMSE. The split contains 13,825 training, 3,461 validation and 4,327 test records (21,436 unique property IDs overall). Both models use validation-based early stopping.

The historical standardized MSE and batch-aggregated R² are not directly comparable to the revised original-unit metrics. The group-aware split protects against repeated-property leakage; it does not establish future market or geographic generalization.

### Fashion CNN classification

The revised notebook corrects the softmax/logits mismatch, keeps each model's history separate, uses image fingerprints to prevent exact duplicate-image leakage across split boundaries, and selects the dropout base architecture on validation accuracy. Random sample indexing no longer uses an inclusive out-of-range upper bound. The original architecture uses four convolution/pooling blocks per model.

A one-epoch integration smoke test of all three CNNs completed using small synthetic, randomly generated inputs with the expected 28×28 shape and all ten class labels. This confirms the revised pipeline can execute, not that it achieves any useful predictive accuracy. No synthetic scores are published.

The original training CSV is stored with Git LFS (pointer object size 133,047,193 bytes). The evaluation environment could read the pointer but could not hydrate the dataset. Fetching the compressed backup also failed. The complete revised CNN experiment remains to be run with the actual course CSVs. The existing historical screenshots and accuracies are not results of the corrected notebook.

## Running and preserving results

- Run `git lfs pull` before using the fashion notebook. Both CSVs must be available locally; the notebook checks for an unresolved LFS pointer.
- Run notebooks from their individual project directories. New metrics and plots are written to `run_outputs/`, which is ignored by Git.
- The corrected notebooks are the main runnable versions. The archived original notebooks still contain their saved outputs; their relative CSV paths refer to their former project directories. To rerun them for historical analysis, copy the notebook into the corresponding current data directory.
- The historical compressed archive remains unverified and is retained for source preservation.
- The requirements file targets the tested Python 3.12 environment. The portable TensorFlow package is specified rather than the Linux CPU-specific build. Exact dependency resolution may vary by platform.
