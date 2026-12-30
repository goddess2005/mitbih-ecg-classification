# Beat-Level Normal and Abnormal ECG Classification on MIT-BIH

**Course:** Biomedical Signal Processing, Fall 2026

**Student name:** Lin Huasheng

**Student ID:** 2315104023

**Date:** 3 January 2027

**Public GitHub repository:** https://github.com/goddess2005/mitbih-ecg-classification

<!-- PAGEBREAK -->

# Abstract

This project investigates whether compact handcrafted waveform and RR-interval features can distinguish normal from abnormal heartbeats in the MIT-BIH Arrhythmia Database under an inter-patient split. Each recording is linearly detrended and filtered with a fourth-order 0.5-40 Hz zero-phase Butterworth band-pass filter. A Pan-Tompkins pipeline detects R peaks, which are matched one-to-one with expert annotations within 150 ms. Each included beat is represented by 64 normalized waveform samples and three rhythm features. Logistic regression is compared with a 300-tree random forest. On the held-out records, the random forest achieved a macro F1 of 0.7861, balanced accuracy of 0.8233, and PR-AUC of 0.7711. These results demonstrate a complete course-level signal-processing workflow while highlighting detection errors and heterogeneous abnormal beats as major sources of uncertainty.

**Keywords:** ECG; MIT-BIH; Pan-Tompkins; heartbeat classification; class imbalance

# 1. Introduction

The MIT-BIH Arrhythmia Database is a widely used ECG benchmark containing ambulatory two-lead recordings and expert beat annotations. It supports a complete pipeline from raw waveform acquisition through signal preprocessing, feature extraction, and supervised classification.

The research question is: **Can handcrafted morphology and RR-interval features distinguish normal from abnormal heartbeats when training and test records come from disjoint subjects?** A record-wise split is used to prevent leakage between beats belonging to the same recording.

The project objectives are to acquire and validate the public dataset, suppress baseline wander and high-frequency noise, detect R peaks, match detections with reference annotations, construct beat-level features, compare two classifiers, and evaluate class-imbalanced performance with F1, balanced accuracy, PR-AUC, per-record metrics, and error analysis.

# 2. Dataset

The MIT-BIH Arrhythmia Database contains 48 half-hour, two-lead ECG recordings sampled at 360 Hz. This project uses a standard record-wise split with 22 training records and 21 test records. Only the first channel of each record is analyzed.

The original annotation symbols are grouped into a binary task. Symbols N, L, R, e, and j are assigned to the normal class. Symbols A, a, J, S, V, r, F, and E are assigned to the abnormal class. Q-class, paced-fusion, unclassifiable, and non-beat annotations are excluded from classifier training and evaluation. They remain available for R-peak detector evaluation where applicable.

| Split | Normal beats | Abnormal beats | Total included beats |
|---|---:|---:|---:|
| Training | 45,606 | 5,017 | 50,623 |
| Test | 41,922 | 5,145 | 47,067 |

![Figure 1. Example test record before and after 0.5-40 Hz zero-phase filtering, with detected R peaks.](../../artifacts/figures/example_record.png)

# 3. Methodology

## 3.1 Preprocessing

Each signal is linearly detrended and passed through a fourth-order Butterworth band-pass filter with cutoffs of 0.5 and 40 Hz. The filter is applied with forward-backward second-order-section filtering, which produces zero phase distortion and reduces the chance that filtering shifts R-peak locations. Samples are converted to physical units by WFDB before preprocessing.

## 3.2 Pan-Tompkins R-peak detection

The Pan-Tompkins implementation applies a 5-15 Hz Butterworth band-pass filter, differentiation, squaring, and a 150 ms moving-window integrator. Candidate energies are separated into QRS and non-QRS groups using the largest gap in log energy within the 35th-85th percentile range, giving a recording-specific adaptive threshold. T-wave-like candidates are suppressed when they occur within 0.36 s and have less than half the integrated amplitude of the previous accepted peak. A 200 ms refractory interval prevents duplicate detections. Integrated peaks are finally moved to the largest nearby QRS slope within a 120 ms search radius.

Detected peaks are compared with expert annotations in the training and test records separately. A one-to-one greedy matcher accepts a pair only when the absolute sample difference is at most 54 samples, corresponding to 150 ms at 360 Hz.

![Figure 2. Selected Pan-Tompkins intermediate signals and detected peaks for a held-out record.](../../artifacts/figures/pan_tompkins_stages.png)

## 3.3 Beat segmentation and feature extraction

For each detected peak matched to an included annotation, a segment from 0.25 s before to 0.45 s after the peak is extracted from the 0.5-40 Hz signal. The 253-sample segment is linearly resampled to 64 points and standardized to zero mean and unit variance. Three rhythm features are added: the previous RR interval, the previous RR interval divided by the local median RR interval, and the local RR standard deviation divided by the local median. Local intervals cover neighboring beats within a radius of three intervals.

The first beat of each record lacks a previous RR and therefore receives missing rhythm features. Training-set column medians fill missing values in both splits. Rhythm features are standardized with training-set means and standard deviations only. The final feature matrix has 67 columns: 64 morphology values and three rhythm values.

## 3.4 Classification models

A logistic regression baseline is trained with balanced class weights, L2 regularization, and a maximum of 2,000 iterations. The final model is a random forest with 300 trees, maximum depth 15, minimum leaf size five, balanced subsampling weights, and a fixed random seed of 42. No synthetic minority oversampling is used.

Evaluation reports accuracy, balanced accuracy, macro precision, macro recall, macro F1, average precision (reported as PR-AUC), confusion matrices, and per-record metrics. Accuracy is treated as secondary because the two classes are highly imbalanced and abnormal beats are heterogeneous.

# 4. Results

## 4.1 R-peak detection

| Split | Sensitivity | PPV | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Training | 0.9927 | 0.9601 | 0.9761 | 50,647 | 2,105 | 374 |
| Test | 0.9971 | 0.9985 | 0.9978 | 47,091 | 71 | 138 |

Micro-averaged detection results combine counts across records. False positives include T waves, noise peaks, and peaked abnormal morphologies. False negatives occur when integration energy is weak or threshold adaptation is unfavorable.

## 4.2 Heartbeat classification

| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.8302 | 0.8528 | 0.6816 | 0.8528 | 0.7140 | 0.6930 |
| Random forest | 0.9063 | 0.8233 | 0.7596 | 0.8233 | 0.7861 | 0.7711 |

For the final random forest, normal-beat precision, recall, and F1 are 0.9640, 0.9295, and 0.9464. For abnormal beats, the corresponding values are 0.5552, 0.7170, and 0.6258. The confusion matrix contains 38,967 true negatives, 2,955 false positives, 1,456 false negatives, and 3,689 true positives.

![Figure 3. Included normal and abnormal beats in the training and test splits.](../../artifacts/figures/class_distribution.png)

![Figure 4. Random forest confusion matrix on the held-out records.](../../artifacts/figures/confusion_matrix_random_forest.png)

![Figure 5. Precision-recall curves of the two classifiers on held-out records.](../../artifacts/figures/precision_recall_curves.png)

## 4.3 Error analysis and feature importance

The five lowest-performing held-out records for the random forest are listed below. Records with very few abnormal beats can have unstable macro metrics because one error changes class recall substantially.

| Record | Beats | Abnormal | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| 232 | 1,780 | 1,382 | 0.4523 | 0.6040 |
| 212 | 2,747 | 0 | 0.4998 | 0.4996 |
| 219 | 2,154 | 72 | 0.5529 | 0.8749 |
| 233 | 3,074 | 846 | 0.5723 | 0.6976 |
| 202 | 2,109 | 49 | 0.5965 | 0.7824 |

![Figure 6. Random forest macro F1 for each held-out record.](../../artifacts/figures/per_record_macro_f1.png)

The strongest impurity-based random forest predictors are listed below. Waveform indices refer to the normalized 64-point morphology representation; the three final indices represent RR timing. High waveform importance indicates that shape distinctions contribute strongly, while rhythm features provide timing context for ectopic beats.

| Predictor | Importance |
|---|---:|
| Previous_RR | 0.157917 |
| RR_Ratio_To_LocalMedian | 0.154994 |
| Local_RR_Variability | 0.078694 |
| Waveform_18 | 0.029731 |
| Waveform_25 | 0.027674 |
| Waveform_37 | 0.023928 |
| Waveform_17 | 0.023446 |
| Waveform_26 | 0.021807 |

![Figure 7. Most important predictors in the random forest model.](../../artifacts/figures/feature_importance.png)

# 5. Discussion

The experiment implements the complete sequence required for a biomedical signal-processing project: data acquisition understanding, preprocessing, QRS detection, annotation matching, feature extraction, classification, and error analysis. The record-wise training/test split avoids same-record leakage and gives a more meaningful estimate of generalization than randomly splitting individual beats.

Balanced accuracy and macro F1 are appropriate because normal beats dominate the database and the abnormal class contains several distinct morphologies. PR-AUC complements F1 by summarizing precision across decision thresholds. The logistic baseline clarifies whether nonlinear interactions in the random forest are useful; the final model is selected a priori as the random forest rather than chosen using test performance.

Detection errors propagate into classification. A missed expert beat removes a possible training example. A false detected peak near a true beat may be matched, while a distant false peak remains unmatched and does not enter classification. Beat windows near record edges are excluded because a complete morphology segment is unavailable.

The binary grouping also makes interpretation difficult: supraventricular ectopy, ventricular ectopy, and fusion beats have different mechanisms and frequencies. Combining them increases abnormal-class heterogeneity and may reduce performance compared with beat-type-specific analysis.

# 6. Limitations

Only the first ECG channel is used. The Pan-Tompkins parameters are fixed after training-set design and are not adapted to every individual recording. The detector can mistake unusual T waves or peaked artifacts for QRS complexes. Feature engineering is deliberately compact and does not include wavelet, interval-template, or deep representation features.

The MIT-BIH database contains a limited number of subjects and reflects specific recording equipment and historical clinical populations. The project performs no external validation, calibration analysis, or clinical outcome assessment. Results describe the public benchmark only and must not be interpreted as evidence of clinical safety or effectiveness.

# 7. Conclusion

This project completed a reproducible, record-wise ECG heartbeat classification experiment using the MIT-BIH Arrhythmia Database. It combines 0.5-40 Hz zero-phase filtering, Pan-Tompkins detection, one-to-one annotation matching, normalized beat morphology, RR-interval features, logistic regression, and random forest classification. The final random forest achieved macro F1 0.7861, balanced accuracy 0.8233, and PR-AUC 0.7711 on the held-out records.

Future improvements include multi-lead fusion, beat-type-specific labels, signal-quality assessment, adaptive threshold searchback, and external validation on other ECG datasets. The complete code, configuration, generated metrics, and figures are available in the public repository listed on the cover page.

# References

1. Moody G B, Mark R G. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 2001, 20(3): 45-50.
2. Pan J, Tompkins W J. A real-time QRS detection algorithm. *IEEE Transactions on Biomedical Engineering*, 1985, 32(3): 230-236.
3. Goldberger A L, Amaral L A N, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*, 2000, 101(23): e215-e220.
4. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 2011, 12: 2825-2830.
5. Virtanen P, Gommers R, Oliphant T E, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 2020, 17: 261-272.

# Reproducibility statement

The random seed, record identifiers, preprocessing settings, model hyperparameters, and output locations are defined in configs/default.yaml. Raw data are downloaded from PhysioNet and excluded from version control. Running python -m ecgcourse train-evaluate regenerates all metrics and figures. Running python -m ecgcourse build-documents regenerates this report and the README PDF from the generated results.
