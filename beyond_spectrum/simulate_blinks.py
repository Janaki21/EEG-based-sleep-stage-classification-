"""Prove the blink check on simulated epochs, where the truth is known, before using it on study data.

Linear noise has no structure beyond its spectrum, so real minus surrogate should be about zero.
Blinks are then added at known times. Three questions:
1. Do blinks alone create a real-minus-surrogate gap?   2. Does removing events close it?
3. Does EOG regression close it (a) when the eye channel is a scaled copy of the blink, and
   (b) when the eye channel sees the blink with a size and sign that vary from blink to blink?
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, sosfiltfilt
from blinks import clean_epoch, find_events, regress_out, robust_sd, slow
from features import complexity
from surrogates import iaaft

FS, N, RUNS = 100, 3000, 60
BAND = butter(4, [.5, 35], "band", fs=FS, output="sos")


def noise(rng, sd):
    """Wake-like EEG: 1/f-like noise plus a fast component."""
    x = sosfiltfilt(BAND, lfilter([1], [1, -.9], rng.standard_normal(N + 1000)) + rng.standard_normal(N + 1000))[500:-500]
    return x / x.std() * sd


def blink_train(rng, n):
    """n blinks of 300 ms (full width about 150 ms at half height), at least 1 s apart. Returns signal, times, shapes."""
    t = np.sort(rng.choice(np.arange(1, N // 100 - 1), n, replace=False)) * 100 + rng.integers(-20, 21, n)
    shape = np.stack([np.exp(-.5 * ((np.arange(N) - c) / 7) ** 2) for c in t])
    size = rng.uniform(80, 150, n)
    return size @ shape, t, shape * size[:, None]


def simulate(seed):
    rng = np.random.default_rng([seed, 99])
    clean, eog_noise = noise(rng, 10), noise(rng, 8)
    blink, times, each = blink_train(rng, 8)
    eeg = clean + blink
    eog = {"linear": eog_noise + 1.5 * blink,
           "variable": eog_noise + (rng.choice([-1, 1], len(times)) * rng.uniform(.6, 2, len(times))) @ each}
    sd = {k: np.array([robust_sd(slow(v))]) for k, v in eog.items()}
    var, _, _ = clean_epoch(eeg, slow(eeg), slow(eog["variable"])[None], sd["variable"], rng)
    signals = {"noise only": clean, "with blinks": eeg, "events removed": var.get("confirmed", eeg), "sham patches": var.get("sham", eeg),
               "EOG regression, linear eye channel": regress_out(eeg, eog["linear"][None]),
               "EOG regression, variable eye channel": regress_out(eeg, eog["variable"][None])}
    found = find_events(slow(eeg)); hit = [np.abs(found - t).min() <= 15 if len(found) else False for t in times]
    rows = []
    for name, x in signals.items():
        a, b = complexity(x), complexity(iaaft(x, rng))
        rows.append(dict(signal=name, seed=seed, match_to_clean=np.corrcoef(x, clean)[0, 1], detected=np.mean(hit),
                         false_events=len(find_events(slow(clean))), **{f"gap_{k}": a[k] - b[k] for k in a}))
    return rows


def main():
    out = Path("results/simulation"); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r for s in range(RUNS) for r in simulate(s)])
    df.to_csv(out / "blink_runs.csv", index=False)
    g = df.drop(columns="seed").groupby("signal", sort=False)
    s = g.mean().join(g[[c for c in df if c.startswith("gap_")]].sem().add_suffix("_se")); s.to_csv(out / "blink_summary.csv")
    print(s.round(4).T.to_string())


if __name__ == "__main__":
    main()
