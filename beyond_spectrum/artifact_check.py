"""Exploratory: does the gain survive removing or adjusting for artifacts? Rules: PROTOCOL.md addendum."""
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import PILOT, columns, compare, kappa_by_person, predict, stage_f1_by_person
from data import NAMES
from evaluate import load_features

OUT = Path("results/artifacts")
SETS = {"Sleep-EDF": ("sleep-edf", "results/full/features", PILOT), "HMC": ("hmc", "results/hmc/features", [])}


def load(name):
    key, folder, exclude = SETS[name]
    df, _ = load_features(folder, exclude)
    df = df.merge(pd.read_csv(OUT / f"features/{key}.csv"), on=["recording", "epoch"], validate="1:1", how="left")
    assert df.eeg_peak.notna().all()
    df["emg_burst"] = 10 ** (df.art__log_emg_max - df.groupby("recording").art__log_emg_mean.transform("median"))
    return df


def random_like(df, drop, seed=0):
    """Mark as many random epochs per person and stage as `drop` does."""
    rng, out = np.random.default_rng(seed), np.zeros(len(df), bool)
    for i in df.groupby(["subject", "stage"]).indices.values():
        out[rng.choice(i, int(drop[i].sum()), replace=False)] = True
    return out


def gains(df, extra=()):
    p = {a: predict(df, columns(df, "spec", *extra, a)) for a in ("real", "surr")}
    return {"kappa": [kappa_by_person(df, p[a]) for a in p], "Wake F1": [stage_f1_by_person(df, p[a], 0) for a in p]}


def main():
    rows, removed, contribution, people = [], [], [], []
    for name in SETS:
        df = load(name)
        light = ((df.eeg_peak > 150) | (df.emg_burst > 5)).to_numpy()
        strict = ((df.eeg_peak > 150) | (df.eog_peak > 150) | (df.emg_burst > 3)).to_numpy()
        for rule, drop in (("Light cleaning", light), ("Strict cleaning", strict)):
            share = pd.Series(drop).groupby(df.stage).mean()
            removed.append(dict(dataset=name, rule=rule, all_epochs=drop.mean(), **{n: share[k] for k, n in enumerate(NAMES)}))
        none = np.zeros(len(df), bool); diff = {}
        for check, drop, extra in (("All epochs", none, ()), ("Light cleaning", light, ()), ("Strict cleaning", strict, ()),
                                   ("Random removal", random_like(df, strict), ()), ("Adjusted", none, ("art",))):
            sub = df[~drop].reset_index(drop=True)
            for metric, (hi, lo) in gains(sub, extra).items():
                rows.append(dict(dataset=name, check=check, metric=metric, epochs=len(sub), level_surrogate=lo.mean(),
                                 level_real=hi.mean(), **compare(hi, lo)))
                diff[check, metric] = hi - lo
                people += [dict(dataset=name, check=check, metric=metric, subject=s, difference=v) for s, v in (hi - lo).items()]
            print(pd.DataFrame(rows[-2:]).to_string(header=False), flush=True)
        for metric in ("kappa", "Wake F1"):
            a, b = diff["Random removal", metric].align(diff["Strict cleaning", metric], join="inner")
            contribution.append(dict(dataset=name, metric=metric, contrast="random removal gain - strict cleaning gain", **compare(a, b)))
    for f, r in (("contrasts", rows), ("removed", removed), ("contribution", contribution), ("per_subject", people)):
        pd.DataFrame(r).to_csv(OUT / f"{f}.csv", index=False)
    print(pd.DataFrame(removed).round(3).to_string(), "\n", pd.DataFrame(contribution).to_string())


if __name__ == "__main__":
    main()
