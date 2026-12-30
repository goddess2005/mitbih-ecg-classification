# MIT-BIH Normal and Abnormal Heartbeat Classification

This repository is the complete implementation for the **Biomedical Signal Processing, Fall 2026** course project:

**Beat-Level Normal and Abnormal ECG Classification on MIT-BIH**

The project answers one research question: can compact handcrafted waveform and RR-interval features distinguish normal from abnormal heartbeats when training and test records come from disjoint subjects? It is an educational signal-processing project and is not a medical device or a diagnostic system.

## What the project does

1. Downloads and validates MIT-BIH Arrhythmia Database records from PhysioNet.
2. Reads the first ECG channel and expert beat annotations through the WFDB Python package.
3. Removes linear trends and applies a fourth-order 0.5-40 Hz zero-phase Butterworth band-pass filter.
4. Detects R peaks with a Pan-Tompkins pipeline: 5-15 Hz band-pass, differentiation, squaring, moving-window integration, adaptive thresholding, T-wave rejection, refractory handling, and local QRS-slope refinement.
5. Matches detected peaks one-to-one with expert annotations within 150 ms.
6. Extracts a 64-point normalized waveform segment from -0.25 s to +0.45 s around each included beat and adds three RR-interval features.
7. Trains logistic regression and a random forest under a record-wise training/test split.
8. Reports R-peak detection performance and class-imbalance-aware heartbeat classification metrics.
9. Generates figures and two English PDF documents from the same generated result files.

## Dataset and split

The MIT-BIH Arrhythmia Database contains 48 half-hour, two-lead ambulatory ECG recordings sampled at 360 Hz. This project uses 43 recordings from the standard inter-patient split:

- Training records: 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, and 230.
- Test records: 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 228, 231, 232, 233, and 234.

No record appears in both splits. Beats from the same subject therefore do not leak across training and test data.

Annotation symbols are grouped as follows:

- Normal: N, L, R, e, and j.
- Abnormal: A, a, J, S, V, r, F, and E.
- Excluded from classification: Q-class, paced-fusion, unclassifiable, and non-beat annotations.

The excluded symbols can still serve as QRS reference annotations during detector evaluation when they represent heartbeats.

## Requirements

- Python 3.11 or 3.12
- Internet access for downloading datasets and Python packages
- About 150 MB of free space for data, packages, models, and outputs

The pinned dependency versions are listed in requirements.txt:

- NumPy 2.2.6
- SciPy 1.15.3
- Matplotlib 3.10.3
- WFDB 4.3.0
- pandas 2.2.3
- scikit-learn 1.6.1
- PyYAML 6.0.2
- ReportLab 4.4.1
- pytest 8.3.5

## Installation

Open PowerShell or a terminal in the repository root.

### Windows PowerShell

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

If Windows blocks activation of the local virtual environment, one of these commands can be used once:

    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

Alternatively, call the environment interpreter directly without activation:

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

### Linux or macOS

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

## Configuration

All experiment settings are stored in configs/default.yaml. Important sections are:

- project: report title, course, student details, submission date, repository URL, and random seed.
- paths: dataset cache, generated artifacts, and PDF output directories.
- dataset: PhysioNet database name and the exact training and test records.
- preprocessing: 0.5-40 Hz band-pass settings.
- pan_tompkins: detector window lengths, threshold parameters, refractory interval, and matching tolerance.
- features: beat segment limits, morphology length, and local RR radius.
- models: logistic-regression and random-forest hyperparameters.

The default random seed is 42. Configuration loading checks that training and test record lists are disjoint. The data cache is placed outside version control, and generated artifacts and locally rendered deliverables are ignored by Git.

Student details and the GitHub URL are used only when building the PDF report. The default configuration already contains the final course-submission values; update them only if the report metadata changes.

## Run the complete workflow

From the activated environment and repository root, run:

    python -m ecgcourse download
    python -m ecgcourse train-evaluate
    python -m ecgcourse build-documents

The same sequence can be started with one command:

    python -m ecgcourse all

The first command downloads the selected records from PhysioNet. The second command reads the records, extracts beats, trains the two classifiers, evaluates the held-out records, and saves metrics and figures. The third command builds both PDFs from the generated results.

If the Python launcher is not available on PATH in PowerShell, replace python with the explicit environment path:

    .\.venv\Scripts\python.exe -m ecgcourse all

## Individual commands

### Download and validate data

    python -m ecgcourse download

Existing complete files are reused. To download all selected records again:

    python -m ecgcourse download --force

The command checks that every selected record has .dat, .hea, and .atr files, verifies a sampling rate of 360 Hz, checks the signal header and annotations, calculates SHA-256 checksums, and writes artifacts/data_manifest.json.

To validate existing local files without downloading:

    python -m ecgcourse validate

### Train and evaluate

    python -m ecgcourse train-evaluate

The command prints processing progress for each record and reports the final random-forest macro F1 and balanced accuracy.

### Build the PDFs

    python -m ecgcourse build-documents

This command reads artifacts/results.json and artifacts/figures, generates the English course report source, and renders:

- deliverables/ECG_Beat_Classification_Report.pdf
- deliverables/README_Code_Documentation.pdf

The generated Markdown report source is stored under artifacts/report_source for inspection. The deliverables folder contains the two required PDF files for course submission and is excluded from version control.

## Algorithm details

### Preprocessing

Each input signal is detrended and filtered with a fourth-order Butterworth band-pass from 0.5 to 40 Hz. Forward-backward second-order-section filtering is used, which is zero phase and reduces R-peak location shifts. The project uses the first channel returned for each MIT-BIH record.

### Pan-Tompkins detection

The detector applies a 5-15 Hz band-pass filter, derivative, squaring operation, and 150 ms moving-window integrator. Candidate energies are separated into QRS and non-QRS groups using the largest gap in log energy within the 35th-85th percentile range, giving a recording-specific adaptive threshold. T-wave-like candidates within 0.36 s of the previous accepted peak are suppressed when their integrated amplitude is less than half that of the previous peak. The refractory interval is 200 ms. Each accepted integrated peak is moved to the largest nearby QRS slope within a 120 ms search radius.

Detected peaks are compared with all heartbeats in the expert annotation stream using a one-to-one greedy matcher. A detection and a reference beat match when their sample difference is at most 0.15 s.

### Feature extraction

For every detected peak matched to an included beat:

- The filtered ECG is segmented from 0.25 s before to 0.45 s after the detected R peak.
- The segment is linearly resampled to 64 points.
- The 64-point morphology is standardized to zero mean and unit standard deviation.
- Previous RR interval is computed from adjacent matched QRS peaks.
- RR ratio is previous RR divided by the median of up to seven nearby RR intervals.
- RR variability is the local RR standard deviation divided by the local median.
- The first beat of a record has missing RR values.

Missing features are filled with training-set column medians. The three rhythm features are standardized using training-set means and standard deviations only.

### Models

Logistic regression is the interpretable linear baseline. It uses L2 regularization and balanced class weights.

The final model is a random forest with 300 trees, maximum depth 15, minimum leaf size five, balanced subsampling weights, and a fixed random seed. No minority oversampling is used. The final-model designation is fixed before test evaluation.

### Metrics

R-peak detection reports true positives, false positives, false negatives, sensitivity, positive predictive value, and F1.

Classification reports:

- Accuracy
- Balanced accuracy
- Per-class precision, recall, and F1
- Macro precision, macro recall, and macro F1
- PR-AUC, calculated as average precision of the abnormal class
- Confusion matrix
- Per-record metrics for both models
- Impurity-based random-forest feature importance

Accuracy is supplementary because the abnormal class is heterogeneous and much less frequent than the normal class.

## Generated files

Running train-evaluate creates:

- artifacts/models.joblib: trained models, feature names, and training-only preprocessing statistics.
- artifacts/processed_dataset.npz: processed train and test arrays for inspection.
- artifacts/results.json: complete structured experiment results used by report generation.
- artifacts/results_summary.md: compact human-readable tables.
- artifacts/classification_metrics.csv: overall test metrics for both models.
- artifacts/rpeak_detection_metrics.csv: per-record QRS detector results.
- artifacts/per_record_metrics.csv: per-record classification results.
- artifacts/class_distribution.csv: included beat counts.
- artifacts/predictions.csv: held-out beat predictions and abnormal-class probabilities.
- artifacts/figures/example_record.png: raw and filtered ECG with detected peaks.
- artifacts/figures/pan_tompkins_stages.png: detector intermediate signals.
- artifacts/figures/class_distribution.png: class frequencies in both splits.
- artifacts/figures/confusion_matrix_random_forest.png: final-model confusion matrix.
- artifacts/figures/precision_recall_curves.png: PR curves for both classifiers.
- artifacts/figures/per_record_macro_f1.png: final-model performance by record.
- artifacts/figures/feature_importance.png: strongest random-forest predictors.

Raw MIT-BIH files are downloaded to the cache configured in paths.data_dir and are not intended for version control. Trained model files and all generated metrics are also excluded from Git so that the public repository contains reproducible source rather than experiment artifacts.

## Reproducibility

To reproduce all reported values from a clean clone:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m ecgcourse all

The random seed is 42. Data record identities and hyperparameters are stored in configs/default.yaml. Training statistics for imputation and scaling are calculated only from training records. The test records are processed without fitting preprocessing statistics to them. The report reads metrics from artifacts/results.json, and figures are produced from the processed arrays, reducing the risk of transcription errors.

Small numeric differences can occur between operating systems, BLAS implementations, or package versions. The pinned requirements define the reference environment.

## Automated tests

Run the focused test suite with:

    python -m pytest -q

Tests cover record-split disjointness, annotation-to-binary label mapping, one-to-one peak matching, detector counting, signal filtering, and a periodic synthetic QRS detection case.

## Troubleshooting

### python is not recognized

The Python launcher may not have been enabled during installation. Call the environment interpreter explicitly:

    .\.venv\Scripts\python.exe -m ecgcourse all

If the virtual environment has not yet been created, use the full installed Python path once:

    & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv

### PowerShell blocks Activate.ps1

Use the environment interpreter directly, or permit locally created scripts for the current user:

    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

### Download fails

Check that PhysioNet is reachable in a browser. The official dataset page is:

    https://physionet.org/content/mitdb/1.0.0/

Rerun:

    python -m ecgcourse download

### Fewer than two Pan-Tompkins candidate peaks

Check that data_dir points to the downloaded MIT-BIH records and that the first channel is valid. Run python -m ecgcourse validate to inspect required files.

### PDF image is missing

Run train-evaluate before build-documents. The report builder intentionally stops if an expected figure does not exist.

### Report contains missing student details

Edit the project section of configs/default.yaml, including student_name, student_id, submission_date, and github_url. Then rebuild:

    python -m ecgcourse build-documents

## Limitations and responsible use

This project is a course-level benchmark. It uses one ECG channel, a binary grouping of heterogeneous abnormal rhythms, compact handcrafted features, and a limited historical dataset. Automatic peak errors propagate into later stages. There is no external validation, calibration analysis, or clinical evaluation.

The results must not be used for diagnosis, treatment selection, or claims about a medical device. A public GitHub repository is for reproducibility and education only.

## License

The project source code is released under the MIT License. The MIT-BIH Arrhythmia Database and PhysioNet resources retain their own terms and citation requirements.

## References

1. Moody G B, Mark R G. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 2001, 20(3): 45-50.
2. Pan J, Tompkins W J. A real-time QRS detection algorithm. IEEE Transactions on Biomedical Engineering, 1985, 32(3): 230-236.
3. Goldberger A L, Amaral L A N, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation, 2000, 101(23): e215-e220.
4. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python. Journal of Machine Learning Research, 2011, 12: 2825-2830.
5. Virtanen P, Gommers R, Oliphant T E, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature Methods, 2020, 17: 261-272.
