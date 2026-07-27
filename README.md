# EEG Mental Workload Classification

A pipeline for classifying mental workload from EEG data using the 
[STEW dataset](https://ieee-dataport.org/open-access/stew-simultaneous-task-eeg-workload-dataset) 
(Simultaneous Task EEG Workload, 48 subjects).

## Results
- 91% cross-validation accuracy (5-fold stratified)
- Binary classification: low vs high workload
- Balanced performance across both classes

## Pipeline
1. Load raw EEG (14 channels, 128 Hz, Emotiv EPOC)
2. Trim 15s transitions at start and end of each recording
3. Bandpass filter 1–50 Hz (4th order Butterworth)
4. Clip artefacts (3 SD threshold per channel)
5. Epoch into 8-second windows with 4-second overlap
6. Extract log band power features (theta, alpha, beta × 14 channels = 42 features)
7. Classify with SVM (RBF kernel) + StandardScaler

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install mne numpy scipy scikit-learn matplotlib
```

## Usage
Download the STEW dataset and place files in `dataset/`, then:
```bash
python3 code/pipeline.py
```

## Notes
Dataset not included in this repo (too large, third-party data).