import numpy as np
import os
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, classification_report

CHANNEL_NAMES = ['AF3','F7','F3','FC5','T7','P7','O1','O2','P8','T8','FC6','F4','F8','AF4']
SFREQ = 128
WINDOW_SEC = 8
STEP_SEC = 4
DATASET_PATH = '/Users/davidwheatley/Documents/eeg_workload/dataset'

BANDS = {'theta': (4, 8), 'alpha': (8, 12), 'beta': (12, 30)}

def load_eeg(filepath):
    return np.loadtxt(filepath)

def preprocess(data, sfreq, lowcut=1, highcut=50):
    sos = signal.butter(4, [lowcut, highcut], btype='band', fs=sfreq, output='sos')
    return signal.sosfilt(sos, data, axis=0)

def clip_artefacts(data, threshold_std=3):
    """Clip extreme values, preserving all 14 channels."""
    std_per_channel = np.std(data, axis=0)
    mean_per_channel = np.mean(data, axis=0)
    for ch in range(data.shape[1]):
        upper = mean_per_channel[ch] + threshold_std * std_per_channel[ch]
        lower = mean_per_channel[ch] - threshold_std * std_per_channel[ch]
        data[:, ch] = np.clip(data[:, ch], lower, upper)
    return data

def make_windows(data, sfreq, window_sec, step_sec):
    win = int(window_sec * sfreq)
    step = int(step_sec * sfreq)
    windows = []
    start = 0
    while start + win <= len(data):
        windows.append(data[start:start + win])
        start += step
    return np.array(windows)

def band_power_features(windows, sfreq, bands):
    features = []
    for win in windows:
        row = []
        for low, high in bands.values():
            sos = signal.butter(4, [low, high], btype='band', fs=sfreq, output='sos')
            filt = signal.sosfilt(sos, win, axis=0)
            power = np.mean(filt ** 2, axis=0)
            row.extend(power)
        features.append(row)
    return np.array(features)

def process_subject(subj_id):
    lo_path = os.path.join(DATASET_PATH, f'sub{subj_id:02d}_lo.txt')
    hi_path = os.path.join(DATASET_PATH, f'sub{subj_id:02d}_hi.txt')

    lo = load_eeg(lo_path)
    hi = load_eeg(hi_path)

    # Trim transitions
    trim = 15 * SFREQ
    lo = lo[trim:-trim, :]
    hi = hi[trim:-trim, :]

    # Filter
    lo_filt = preprocess(lo, SFREQ)
    hi_filt = preprocess(hi, SFREQ)

    # Clip artefacts
    lo_filt = clip_artefacts(lo_filt)
    hi_filt = clip_artefacts(hi_filt)

    # Windows
    lo_wins = make_windows(lo_filt, SFREQ, WINDOW_SEC, STEP_SEC)
    hi_wins = make_windows(hi_filt, SFREQ, WINDOW_SEC, STEP_SEC)

    # Features with log transform
    lo_feats = np.log(band_power_features(lo_wins, SFREQ, BANDS) + 1e-10)
    hi_feats = np.log(band_power_features(hi_wins, SFREQ, BANDS) + 1e-10)

    X = np.vstack([lo_feats, hi_feats])
    y = np.array([0] * len(lo_feats) + [1] * len(hi_feats))

    return X, y

# Loop over all subjects
print("Loading all subjects...")
all_X = []
all_y = []

for subj_id in range(1, 49):
    try:
        X, y = process_subject(subj_id)
        all_X.append(X)
        all_y.append(y)
        print(f"  sub{subj_id:02d}: {X.shape[0]} windows")
    except Exception as e:
        print(f"  sub{subj_id:02d}: FAILED — {e}")

X_all = np.vstack(all_X)
y_all = np.concatenate(all_y)

print(f"\nFull dataset: {X_all.shape[0]} windows, {X_all.shape[1]} features")
print(f"Class balance — low: {np.sum(y_all==0)}, high: {np.sum(y_all==1)}")

# Classify
clf = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1.0, gamma='scale'))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X_all, y_all, cv=cv, scoring='accuracy')

print(f"\n--- Cross-validation results ---")
print(f"Fold accuracies: {[f'{s:.2f}' for s in scores]}")
print(f"Mean accuracy:   {scores.mean():.3f}")
print(f"Std deviation:   {scores.std():.3f}")

# Full report
clf.fit(X_all, y_all)
y_pred = clf.predict(X_all)

print(f"\n--- Classification report (training data) ---")
print(classification_report(y_all, y_pred, target_names=['low', 'high']))

print(f"--- Confusion matrix (training data) ---")
cm = confusion_matrix(y_all, y_pred)
print(f"                 Predicted LOW    Predicted HIGH")
print(f"Actual LOW            {cm[0,0]:<10}       {cm[0,1]:<10}")
print(f"Actual HIGH           {cm[1,0]:<10}       {cm[1,1]:<10}")