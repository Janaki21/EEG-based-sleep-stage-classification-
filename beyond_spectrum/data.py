"""Load Sleep-EDF Cassette or HMC recordings as 30-s single-channel epochs, trimmed around sleep."""
import argparse, re
from pathlib import Path
import numpy as np
import mne

STAGES = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
          "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4,
          "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3}       # last three: HMC
NAMES = ["W", "N1", "N2", "N3", "REM"]
EPOCH_S, FS, TRIM_EPOCHS = 30, 100, 60          # keep 30 min of wake either side of sleep
MISSING = {39, 68, 69, 78, 79}                  # subjects absent from the Cassette set


def find_pairs(folder):
    """Pair each PSG with its hypnogram. SC4ssN: ss = subject, N = night."""
    hyps = {p.name[:7]: p for p in Path(folder).rglob("SC4*-Hypnogram.edf")}
    return [(p, hyps[p.name[:7]]) for p in sorted(Path(folder).rglob("SC4*-PSG.edf"))
            if p.name[:7] in hyps]


def find_pairs_hmc(folder):
    """Pair each SNxxx.edf with its scoring file."""
    return [(p, p.with_name(p.stem + "_sleepscoring.edf")) for p in sorted(Path(folder).rglob("SN???.edf"))
            if p.with_name(p.stem + "_sleepscoring.edf").exists()]


def load_recording(psg, hyp, channel="Fpz-Cz"):
    """Return epochs in microvolts, labels, and epoch index, plus subject and night."""
    raw = mne.io.read_raw_edf(psg, preload=False, verbose=False)
    ch = next(c for c in raw.ch_names if channel in c)
    raw.pick([ch]).load_data(verbose=False)
    assert raw.info["sfreq"] == FS, f"unexpected sampling rate {raw.info['sfreq']}"
    raw.filter(0.5, 35.0, verbose=False)
    X, y, idx = to_epochs(raw.get_data()[0] * 1e6, hyp)
    m = re.match(r"SC4(\d\d)(\d)", Path(psg).name)
    return X, y, idx, m.group(1), m.group(2)


def load_hmc(psg, hyp, channel="C4-M1"):
    """As load_recording: same filter, then resampled from 256 to 100 Hz. One recording per person."""
    raw = mne.io.read_raw_edf(psg, preload=False, verbose=False)
    ch = next(c for c in raw.ch_names if channel in c)
    raw.pick([ch]).load_data(verbose=False)
    raw.filter(0.5, 35.0, verbose=False)
    raw.resample(FS, verbose=False)
    X, y, idx = to_epochs(raw.get_data()[0] * 1e6, hyp)
    return X, y, idx, Path(psg).stem, "1"


def to_epochs(x, hyp):
    """Cut a filtered signal into scored epochs, trimmed around sleep."""
    n = EPOCH_S * FS
    y = np.full(len(x) // n, -1)
    for onset, dur, desc in zip(*(getattr(mne.read_annotations(hyp), k)
                                  for k in ("onset", "duration", "description"))):
        if desc in STAGES:
            a = int(round(onset / EPOCH_S))
            y[a:a + int(round(dur / EPOCH_S))] = STAGES[desc]
    X = x[:len(y) * n].reshape(len(y), n)
    asleep = np.where(y > 0)[0]
    keep = np.zeros(len(y), bool)
    keep[max(0, asleep[0] - TRIM_EPOCHS):asleep[-1] + TRIM_EPOCHS + 1] = True
    keep &= (y >= 0) & (X.std(axis=1) > 1e-3)
    return X[keep], y[keep], np.where(keep)[0]


def download(n_subjects, folder):
    subjects = [s for s in range(83) if s not in MISSING][:n_subjects]
    for s in subjects:
        mne.datasets.sleep_physionet.age.fetch_data(
            subjects=[s], recording=[1, 2], path=folder, on_missing="warn")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Download Sleep-EDF Cassette from PhysioNet")
    p.add_argument("--subjects", type=int, default=20)
    p.add_argument("--folder", default="data/sleep-edf")
    a = p.parse_args()
    Path(a.folder).mkdir(parents=True, exist_ok=True)
    download(a.subjects, a.folder)
    print(len(find_pairs(a.folder)), "recordings ready")
