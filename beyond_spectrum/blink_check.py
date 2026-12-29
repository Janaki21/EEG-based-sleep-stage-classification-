"""Exploratory: blinks, per-epoch spectrum error and a null calibration. Rules: PROTOCOL.md, second addendum."""
from pathlib import Path
import pandas as pd
from analysis import PILOT, columns, compare, kappa_by_person, predict, stage_f1_by_person
from artifact_check import random_like
from evaluate import load_features
from data import NAMES
from features import MAX_SPECTRUM_ERROR

OUT = Path("results/blinks")
SETS = {"Sleep-EDF": ("sleep-edf", "results/full/features", PILOT), "HMC": ("hmc", "results/hmc/features", [])}


def read(key, kind):
    folder = OUT / "features" / key
    assert (folder / "complete").exists(), f"run blink_features.py {key} first"
    return pd.concat([pd.read_csv(f) for f in sorted(folder.glob(f"*_{kind}.csv")) if f.stat().st_size > 5], ignore_index=True)


def swap(df, rows, variant):
    """The main table with the changed epochs' features replaced by their cleaned versions."""
    r = rows[rows.variant == variant].set_index(["recording", "epoch"])
    out = df.set_index(["recording", "epoch"]).copy(); cols = columns(df, "spec", "real", "surr")
    assert r.index.isin(out.index).all() and r.index.is_unique
    out.loc[r.index, cols] = r[cols]
    return out.reset_index(), len(r)


def gains(df, a="real", b="surr"):
    p = [predict(df, columns(df, "spec", k)) for k in (a, b)]
    return {"kappa": [kappa_by_person(df, q) for q in p], "Wake F1": [stage_f1_by_person(df, q, 0) for q in p]}


def main():
    rows, contrib, null, events, regress, people = [], [], [], [], [], []
    for name, (key, folder, exclude) in SETS.items():
        df, _ = load_features(folder, exclude); r = read(key, "rows")
        bad = (df.qc__spectrum_error >= MAX_SPECTRUM_ERROR).to_numpy()
        tables = {"Original": (df, 0)}
        for label, v in (("Eye-confirmed events removed", "confirmed"), ("Sham patches", "sham"), ("All brief events removed", "all")):
            tables[label] = swap(df, r, v)
        tables["High-error epochs dropped"] = (df[~bad].reset_index(drop=True), int(bad.sum()))
        tables["Random epochs dropped"] = (df[~random_like(df, bad)].reset_index(drop=True), int(bad.sum()))
        diff = {}
        for check, (t, changed) in tables.items():
            for metric, (hi, lo) in gains(t).items():
                diff[check, metric] = hi - lo
                rows.append(dict(dataset=name, check=check, metric=metric, epochs=len(t), epochs_changed=changed, **compare(hi, lo)))
                people += [dict(dataset=name, check=check, metric=metric, subject=s, difference=v) for s, v in (hi - lo).items()]
            print(pd.DataFrame(rows[-2:]).to_string(header=False), flush=True)
        for label, a, b in (("sham patches - eye-confirmed removal", "Sham patches", "Eye-confirmed events removed"),
                            ("original - all brief events removed", "Original", "All brief events removed"),
                            ("random drop - high-error drop", "Random epochs dropped", "High-error epochs dropped")):
            for metric in ("kappa", "Wake F1"):
                x, y = diff[a, metric].align(diff[b, metric], join="inner")
                contrib.append(dict(dataset=name, contrast=label, metric=metric, **compare(x, y)))
        base = kappa_by_person(df, predict(df, columns(df, "spec", "surr")))
        for d in range(2, 6):
            null.append(dict(dataset=name, contrast=f"surrogate draw {d} - draw 1",
                             **compare(kappa_by_person(df, predict(df, columns(df, "spec", f"surr{d}"))), base)))
        c = read(key, "counts"); m = c.groupby("stage")[["events", "eye_confirmed", "chance_confirmed"]].mean()
        events += [dict(dataset=name, stage=NAMES[k], **v) for k, v in m.iterrows()]
        g = read(key, "regression")
        regress.append(dict(dataset=name, recordings=len(g), median_variance_removed=g.variance_removed.median(),
                            max_variance_removed=g.variance_removed.max(), worst_injected_recovery_error=g.injected_recovery_error.max()))
    for f, t in (("contrasts", rows), ("contribution", contrib), ("null", null), ("events", events), ("regression", regress), ("per_subject", people)):
        pd.DataFrame(t).to_csv(OUT / f"{f}.csv", index=False)
    for t in (contrib, null, events, regress): print(pd.DataFrame(t).round(4).to_string(), "\n")


if __name__ == "__main__":
    main()
