"""Spectral features, and complexity features for real epochs and their surrogates."""
import argparse, os, zlib
from pathlib import Path
import antropy as ant
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch
from data import FS, find_pairs, find_pairs_hmc, load_hmc, load_recording
from surrogates import iaaft, spectrum_error, welch_error, windowed_surrogate

MAX_SPECTRUM_ERROR = 0.02                          # recordings above this are flagged
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 16), "beta": (16, 30)}


def spectral(x):
    f, p = welch(x, FS, nperseg=4 * FS)
    m = (f >= 0.5) & (f <= 30)
    f, p = f[m], p[m] + 1e-12
    power = {b: p[(f >= lo) & (f < hi)].sum() for b, (lo, hi) in BANDS.items()}
    total = p.sum()
    out = {f"log_{b}": np.log10(v) for b, v in power.items()}
    out |= {f"rel_{b}": v / total for b, v in power.items()}
    q, c = p / total, np.cumsum(p) / total
    out["spec_entropy"] = -(q * np.log2(q)).sum()
    out["sef50"], out["sef95"] = f[np.searchsorted(c, .5)], f[np.searchsorted(c, .95)]
    fit = (f >= 2) & ~((f >= 7) & (f <= 16))        # leave out alpha and spindle peaks
    slope, offset = np.polyfit(np.log10(f[fit]), np.log10(p[fit]), 1)
    out["ap_exponent"], out["ap_offset"] = -slope, offset
    return out


def complexity(x):
    return {"sampen": ant.sample_entropy(x), "apen": ant.app_entropy(x),
            "permen": ant.perm_entropy(x, normalize=True), "higuchi": ant.higuchi_fd(x),
            "lzc": ant.lziv_complexity((x > np.median(x)).astype(int), normalize=True)}


def epoch_row(x, seed, n_surr):
    rng = np.random.default_rng(seed)
    real = complexity(x)
    surr, err = [], []
    for _ in range(n_surr):
        s = iaaft(x, rng)
        surr.append(complexity(s)); err.append(spectrum_error(x, s))
    surr = pd.DataFrame(surr)
    row = {f"spec__{k}": v for k, v in spectral(x).items()}
    row |= {f"real__{k}": v for k, v in real.items()}
    row |= {f"surr__{k}": surr[k].iloc[0] for k in real}          # ONE surrogate: same noise as real
    for d in range(1, n_surr):                                     # further draws, for the seed check
        row |= {f"surr{d + 1}__{k}": surr[k].iloc[d] for k in real}
    row |= {f"resid__{k}": real[k] - surr[k].mean() for k in real} # part the spectrum cannot explain
    row["qc__spectrum_error"] = np.mean(err)
    return row


def epoch_row_windowed(x, seed):
    """Complexity features of the windowed surrogate only; joined to the main features by epoch."""
    s = windowed_surrogate(x, np.random.default_rng(seed + [5]))
    return {f"wind__{k}": v for k, v in complexity(s).items()} | {"qc__spectrum_error": welch_error(x, s)}


def save_atomic(df, dest):
    """Write then rename, so an interrupted run never leaves a partial file that looks finished."""
    tmp = dest.with_suffix(".tmp"); df.to_csv(tmp, index=False); os.replace(tmp, dest)


def write_complete(out, names):
    """List every finished recording with its spectrum error. evaluate.py requires this file."""
    rows = []
    for name in names:
        d = pd.read_csv(out / f"{name}.csv")
        e = d["qc__spectrum_error"].mean()
        rows.append(dict(recording=name, epochs=len(d), mean_spectrum_error=e,
                         flagged=bool(e >= MAX_SPECTRUM_ERROR)))
    qc = pd.DataFrame(rows); save_atomic(qc, out / "complete.csv")
    print(f"{len(qc)} recordings complete, {qc.flagged.sum()} flagged for spectrum error")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results/features")
    p.add_argument("--surrogates", type=int, default=5)
    p.add_argument("--dataset", choices=["sleep-edf", "hmc"], default="sleep-edf")
    p.add_argument("--channel", help="default: Fpz-Cz for sleep-edf, C4-M1 for hmc")
    p.add_argument("--windowed", action="store_true", help="features of the windowed surrogate only")
    p.add_argument("--jobs", type=int, default=-1)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    find, load, channel, width = ((find_pairs, load_recording, "Fpz-Cz", 7) if a.dataset == "sleep-edf"
                                  else (find_pairs_hmc, load_hmc, "C4-M1", 5))
    pairs = find(a.data)
    if not pairs:
        raise SystemExit(f"No recordings found in {a.data}")
    for psg, hyp in pairs:
        dest = out / f"{psg.name[:width]}.csv"
        if dest.exists():                                        # safe to stop and resume
            continue
        X, y, idx, subject, night = load(psg, hyp, a.channel or channel)
        base = zlib.crc32(psg.name[:width].encode())
        rows = Parallel(n_jobs=a.jobs, batch_size=8)(
            delayed(epoch_row_windowed)(x, [base, int(i)]) if a.windowed
            else delayed(epoch_row)(x, [base, int(i)], a.surrogates) for x, i in zip(X, idx))
        df = pd.DataFrame(rows)
        df.insert(0, "stage", y); df.insert(0, "epoch", idx)
        df.insert(0, "night", night); df.insert(0, "subject", subject)
        save_atomic(df, dest)
        print(dest.name, len(df), "epochs, spectrum error %.4f" % df["qc__spectrum_error"].mean(), flush=True)
    write_complete(out, [psg.name[:width] for psg, _ in pairs])


if __name__ == "__main__":
    main()
