"""Check the windowed surrogate on simulated signals before it touches real data.

Each simulated epoch is linear 1/f-like noise whose amplitude does or does not change slowly.
Reported: how well each surrogate follows the true amplitude change, its spectrum error, and the
sample entropy gap to the original (which should vanish when only slow change is present).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, sosfiltfilt
from features import complexity
from surrogates import iaaft, welch_error, windowed_surrogate

FS, N = 100, 3000
T = np.arange(N) / FS
SOS = butter(4, [.5, 35], "band", fs=FS, output="sos")
ENVELOPES = {"stationary": np.ones(N), "ramp": np.linspace(.4, 1.6, N),
             "slow wave (30 s)": 1 + .7 * np.sin(2 * np.pi * T / 30),
             "step at 15 s": np.where(T < 15, .5, 1.5)}


def linear_noise(rng, pad=500):
    x = lfilter([1], [1, -.95], rng.standard_normal(N + 2 * pad))
    return sosfiltfilt(SOS, x)[pad:-pad] * 10


def local_rms(x, win=500, hop=250):
    return np.array([x[a:a + win].std() for a in range(0, len(x) - win + 1, hop)])


def simulate(name, n):
    env, rows = ENVELOPES[name], []
    for seed in range(n):
        rng = np.random.default_rng([seed, 2024])   # not the seeds used to design it
        x = linear_noise(rng) * env
        sx, rx = complexity(x), local_rms(x)
        target = np.array([np.sqrt((env[a:a + 500] ** 2).mean()) for a in range(0, N - 499, 250)])
        for kind, make in (("iaaft", iaaft), ("windowed", windowed_surrogate)):
            s = make(x, rng); r = local_rms(s)
            k = len(r) // 2
            rows.append(dict(signal=name, surrogate=kind, seed=seed, welch_error=welch_error(x, s),
                             envelope_r=np.corrcoef(r, target)[0, 1] if target.std() > 1e-9 else np.nan,
                             late_early_ratio=r[k + 1:].mean() / r[:k].mean(),
                             signal_ratio=rx[k + 1:].mean() / rx[:k].mean(),
                             **{f"gap_{f}": sx[f] - v for f, v in complexity(s).items()}))
    return rows


if __name__ == "__main__":
    out = Path("results/simulation"); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r for name in ENVELOPES for r in simulate(name, 40)])
    df.to_csv(out / "windowed_surrogate_runs.csv", index=False)
    g = df.drop(columns="seed").groupby(["signal", "surrogate"])
    summary = g.mean().join(g[[c for c in df if c.startswith("gap_")]].sem().add_suffix("_se"))
    summary.to_csv(out / "windowed_surrogate_summary.csv")
    print(summary.round(4).T.to_string())
