import mne
import numpy as np


def preprocessing_func(data, channel_names, fs):
    
    info = mne.create_info(ch_names=channel_names, sfreq=fs, ch_types=["eeg"] * len(channel_names))
    raw = mne.io.RawArray(data, info, verbose=False)

    # Average reference over all channels
    raw.set_eeg_reference("average", verbose=False)

    # 0.5-45 Hz zero-phase FIR band-pass filter (Hamming window, MNE default)
    raw.filter(l_freq=0.5, h_freq=45.0, fir_design="firwin", phase="zero", verbose=False)

    return raw


def zscore_per_epoch(x):
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return ((x - mean) / (std + 1e-8)).astype(np.float32)



