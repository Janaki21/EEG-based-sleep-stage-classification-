"""Per-epoch artifact measures from the EEG, eye (EOG) and chin muscle (EMG) channels.

Uses no sleep stage and no classifier output. One row per epoch in the feature files.
"""
import argparse, warnings
from pathlib import Path
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from data import EPOCH_S, find_pairs, find_pairs_hmc

CHANNELS = {"sleep-edf": ("Fpz-Cz", "horizontal", "submental"), "hmc": ("C4-M1", "E1-M2", "chin")}


def channel(psg, name, lo, hi):
    raw = mne.io.read_raw_edf(psg, preload=False, verbose=False, include=[
        c for c in mne.io.read_raw_edf(psg, preload=False, verbose=False).ch_names if name in c][:1])
    raw.load_data(verbose=False)
    if lo: raw.filter(lo, hi, verbose=False)
    return raw.get_data()[0] * 1e6, raw.info["sfreq"]


def epochs(x, fs):
    n = int(EPOCH_S * fs)
    return x[:len(x) // n * n].reshape(-1, n)


def measure(psg, stem, dataset, features):
    warnings.filterwarnings("ignore")
    eeg_name, eog_name, emg_name = CHANNELS[dataset]
    keep = pd.read_csv(Path(features) / f"{stem}.csv", usecols=["epoch"]).epoch.to_numpy()
    eeg, eog = (epochs(*channel(psg, c, .5, 35.)) [keep] for c in (eeg_name, eog_name))
    if dataset == "hmc":                              # raw EMG: 1-s RMS of the 10-100 Hz band
        x, fs = channel(psg, emg_name, 10., 100.); e = epochs(x, fs)[keep]
        level = np.sqrt((e.reshape(len(e), EPOCH_S, -1) ** 2).mean(axis=2))
    else:                                             # Sleep-EDF stores EMG as a 1-Hz envelope
        x, fs = channel(psg, emg_name, None, None); e = epochs(x, fs)[keep]
        level = np.abs(e.reshape(len(e), EPOCH_S, -1)).mean(axis=2)
    z = lambda a: (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-9)
    return pd.DataFrame({"recording": stem, "epoch": keep, "eeg_peak": np.abs(eeg).max(axis=1),
                         "art__log_eeg_peak": np.log10(np.abs(eeg).max(axis=1) + 1e-3),
                         "eog_peak": np.abs(eog).max(axis=1), "art__log_eog_peak": np.log10(np.abs(eog).max(axis=1) + 1e-3),
                         "art__log_eog_sd": np.log10(eog.std(axis=1) + 1e-3),
                         "art__eeg_eog_corr": np.abs((z(eeg) * z(eog)).mean(axis=1)),
                         "art__log_emg_mean": np.log10(level.mean(axis=1) + 1e-3),
                         "art__log_emg_max": np.log10(level.max(axis=1) + 1e-3)})


def main():
    p = argparse.ArgumentParser(); p.add_argument("dataset", choices=CHANNELS); a = p.parse_args()
    find, folder, feats, width = ((find_pairs, "data/sleep-edf", "results/full/features", 7) if a.dataset == "sleep-edf"
                                  else (find_pairs_hmc, "data/hmc", "results/hmc/features", 5))
    rows = Parallel(n_jobs=3)(delayed(measure)(psg, psg.name[:width], a.dataset, feats) for psg, _ in find(folder))
    out = Path("results/artifacts/features"); out.mkdir(parents=True, exist_ok=True)
    df = pd.concat(rows, ignore_index=True); df.to_csv(out / f"{a.dataset}.csv", index=False)
    print(a.dataset, df.recording.nunique(), "recordings", len(df), "epochs; missing", int(df.isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
