import math

import numpy as np

def make_base_epochs(raw_recordings, recording_labels, epoch_length, samp_freq):
    """Original non-overlapping epochs as (recording, start, stop, label).
    The train / validation / test split is done on these epochs."""
    win = int(round(epoch_length * samp_freq))
    epochs = []
    for rec, (raw, label) in enumerate(zip(raw_recordings, recording_labels)):
        for start in range(0, raw.n_times - win + 1, win):
            epochs.append((rec, start, start + win, int(label)))
    return epochs


def class_dependent_sliding_window_augmentation(
    raw_recordings,
    recording_labels,
    train_epochs,
    epoch_length,
    samp_freq,
    overlap_non_stress=0.60,
    overlap_stress=0.87,
    output_order="time_first",
):
    """
    Class-dependent sliding-window augmentation (Algorithm 1), intra-subject split.

    Augmented windows are taken only from the training part of each recording,
    so no training window shares a sample with a validation or test epoch.
    The training epochs themselves are also kept. Validation and test data
    stay original and non-overlapping.
    """
    win = int(round(epoch_length * samp_freq))

    # 1) training regions: neighbouring training epochs of a recording form one stretch
    regions = {}
    for rec, start, stop, label in sorted(train_epochs):
        r = regions.setdefault(rec, [])
        if r and start <= r[-1][1]:
            r[-1][1] = max(r[-1][1], stop)
        else:
            r.append([start, stop])

    # 2) sliding windows with the overlap of the recording's class,
    #    kept only if the whole window lies inside a training region
    windows = list(train_epochs)
    seen = {(rec, start) for rec, start, _, _ in train_epochs}
    for rec, (raw, label) in enumerate(zip(raw_recordings, recording_labels)):
        overlap = overlap_stress if label == 1 else overlap_non_stress
        step = max(1, math.floor(win * (1.0 - overlap)))
        for start in range(0, raw.n_times - win + 1, step):
            inside = any(a <= start and start + win <= b for a, b in regions.get(rec, []))
            if inside and (rec, start) not in seen:
                windows.append((rec, start, start + win, int(label)))
                seen.add((rec, start))

    # 3) cut the windows
    X = np.stack([raw_recordings[rec].get_data(start=start, stop=stop)
                  for rec, start, stop, _ in windows]).astype(np.float32)   # epochs x channels x samples
    y = np.array([label for _, _, _, label in windows], dtype=np.int32)
    if output_order == "time_first":
        X = np.transpose(X, (0, 2, 1))                                       # epochs x samples x channels
    return X, y
