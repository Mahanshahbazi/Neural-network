# Reproducibility and evaluation notes

The original notebooks and recorded outputs are preserved. The results in the main README are transcribed from those outputs; the models have not been retrained or independently benchmarked.

## Environment and data

- Python 3.10 or 3.11 is a reasonable starting point for a new environment; the notebooks record different historical Python installations. Exact environment versions were not archived.
- The requirements file lists imported libraries and conservative NumPy/pandas constraints for legacy notebook syntax. It is not a tested lockfile.
- Each notebook expects its CSV files relative to its working directory.
- `projects/03-fashion-image-classification/train_data.csv` is tracked with Git LFS and its pointer records an object size of 133,047,193 bytes. Run `git lfs pull` and check that the CSV has been hydrated. Availability of the remote LFS object has not been independently tested.
- The original compressed archive has not been extracted or compared with the notebooks; it is retained as a historical backup.

## Binary classification

- Imputation is performed before the train/test split, allowing held-out information to influence preprocessing. In a revised experiment, fit imputation parameters only on the training data.
- The feature names and prediction function indicate a diabetes-related schema, while the assignment calls the task fatty-liver prediction. The actual clinical meaning of the target is unresolved. Report only binary label metrics and do not use the model for diagnosis.
- The recorded confusion matrix yields 375 correct classifications out of 400 (93.75%); the notebook rounds accuracy to 0.94.

## House-price regression

- Separate calls to `fit_transform` on validation and test inputs create inconsistent feature scaling and use held-out statistics. A revised evaluation should fit an input scaler on training data only and apply that same transform to all subsets.
- Keep a separate target scaler, retain its parameters and calculate metrics in both standardized space and original price units when appropriate.
- The custom R² function operates on batches, so its aggregated value is not necessarily the dataset-wide coefficient of determination. Calculate R² directly over all held-out predictions for a revised experiment.
- The recorded values are educational outputs from the original pipeline, not corrected performance estimates.

## Fashion image classification

- All three CNNs use a softmax final activation while configuring sparse categorical cross-entropy with `from_logits=True`. The preserved training output includes a warning about this inconsistency. A revised version should use `from_logits=False` with softmax, or remove softmax and retain the logits configuration.
- The average-pooling model does not assign its training history to the variable used for its learning-curve plot. The plotted history can therefore refer to the first model. Its recorded evaluation and classification report are distinct, but its learning curve should not be used for a model-to-model comparison.
- Comparing models on the same test split, and selecting a model for further design based on test accuracy, does not constitute a fully independent final evaluation. A revised experiment should select using validation data and reserve test data for the final assessment.
- Training seeds are not consistently controlled. Exact recorded results should not be expected from every run.
- The random sample visualization uses an inclusive upper index and may rarely index past the training array. A revised version should use an exclusive upper bound.

These notes identify changes suitable for a separate, corrected experiment without altering the historical source or recorded results.
