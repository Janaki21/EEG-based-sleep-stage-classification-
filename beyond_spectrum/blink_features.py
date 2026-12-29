"""Rebuild features for every epoch changed by blink removal. Unchanged epochs keep their main features.

Integrity check in every recording: features recomputed from an untouched epoch must equal the stored ones.
"""
import argparse, warnings, zlib
from pathlib import Path
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from analysis import PILOT
from blinks import clean_epoch, eye_moves, find_events, regress_out, robust_sd, slow
from data import EPOCH_S, FS, find_pairs, find_pairs_hmc
from features import epoch_row, save_atomic

SETS = {"sleep-edf": (find_pairs, "data/sleep-edf", "results/full/features", 7, ["Fpz-Cz", "horizontal"]),
        "hmc": (find_pairs_hmc, "data/hmc", "results/hmc/features", 5, ["C4-M1", "E1-M2", "E2-M2"])}
N = EPOCH_S * FS


def load_channels(psg, names):
    """EEG then eye channels, processed exactly as in data.py, in microvolts."""
    raw = mne.io.read_raw_edf(psg, preload=False, verbose=False)
    pick = [next(c for c in raw.ch_names if n in c) for n in names]
    raw.pick(pick).load_data(verbose=False).filter(.5, 35., verbose=False)
    if raw.info["sfreq"] != FS: raw.resample(FS, verbose=False)
    return np.stack([raw.get_data([c])[0] for c in pick]) * 1e6


def recording(psg, stem, dataset, features):
    warnings.filterwarnings("ignore")
    main = pd.read_csv(Path(features) / f"{stem}.csv", dtype={"subject": str, "night": str})
    x = load_channels(psg, SETS[dataset][4]); s = slow(x)
    sd, base = robust_sd(s[1:], axis=1), zlib.crc32(stem.encode())
    rows, counts, first = [], [], True
    for i, stage in zip(main.epoch, main.stage):
        q = slice(i * N, (i + 1) * N); eeg, eeg_slow, eye = x[0, q], s[0, q], s[1:, q]
        variants, n_all, n_eye = clean_epoch(eeg, eeg_slow, eye, sd, np.random.default_rng([base, int(i), 9]))
        # chance level: the same events against eye signals shifted by half an epoch
        chance = sum(eye_moves(e, np.roll(eye, N // 2, axis=1), sd) for e in find_events(eeg_slow))
        counts.append(dict(recording=stem, epoch=i, stage=stage, events=n_all, eye_confirmed=n_eye, chance_confirmed=chance))
        if first:
            r = epoch_row(eeg, [base, int(i)], 1); stored = main[main.epoch == i].iloc[0]
            for k, v in r.items():
                if k.split("__")[0] in ("spec", "real", "surr"):
                    assert np.isclose(v, stored[k], rtol=1e-6, atol=1e-8), f"{stem} epoch {i}: {k} {v} != stored {stored[k]}"
            first = False
        for name, y in variants.items():
            r = epoch_row(y, [base, int(i)], 1)                     # same random seed as the main surrogate
            rows.append(dict(recording=stem, epoch=i, variant=name, **{k: v for k, v in r.items() if not k.startswith("resid")}))
    wake = np.concatenate([np.arange(i * N, (i + 1) * N) for i in main.epoch[main.stage == 0]]) if (main.stage == 0).any() else None
    reg = {}
    if wake is not None:                                            # would EOG regression have removed anything?
        eeg, eye = x[0, wake], x[1:, wake]
        fixed, control = regress_out(eeg, eye), regress_out(eeg + .3 * eye[0], eye)
        reg = dict(recording=stem, variance_removed=1 - fixed.var() / eeg.var(),
                   injected_recovery_error=np.sqrt(((control - fixed) ** 2).mean()) / (.3 * eye[0].std()))
    return pd.DataFrame(rows), pd.DataFrame(counts), reg


def main():
    p = argparse.ArgumentParser(); p.add_argument("dataset", choices=SETS); a = p.parse_args()
    find, folder, feats, width, _ = SETS[a.dataset]
    out = Path(f"results/blinks/features/{a.dataset}"); out.mkdir(parents=True, exist_ok=True)
    def one(psg):
        stem = psg.name[:width]
        if all((out / f"{stem}_{k}.csv").exists() for k in ("rows", "counts", "regression")): return
        rows, counts, reg = recording(psg, stem, a.dataset, feats)
        save_atomic(rows, out / f"{stem}_rows.csv"); save_atomic(counts, out / f"{stem}_counts.csv")
        save_atomic(pd.DataFrame([reg]), out / f"{stem}_regression.csv"); print(stem, len(rows), flush=True)
    todo = [psg for psg, _ in find(folder) if not (a.dataset == "sleep-edf" and psg.name[3:5] in PILOT)]
    Parallel(n_jobs=8)(delayed(one)(psg) for psg in todo)
    done = {f.name for f in out.glob("*_rows.csv")}
    assert done == {f"{psg.name[:width]}_rows.csv" for psg in todo}, "some recordings are missing"
    (out / "complete").write_text(str(len(done))); print(a.dataset, len(done), "recordings complete")


if __name__ == "__main__":
    main()
