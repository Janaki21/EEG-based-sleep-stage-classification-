"""Subject-independent test of what complexity features add to the power spectrum."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import NAMES

SETS = {"spectral": ["spec"], "complexity": ["real"], "surrogate_complexity": ["surr"],
        "spectral+complexity": ["spec", "real"], "spectral+surrogate": ["spec", "surr"],
        "spectral+residual": ["spec", "resid"]}
CONTRASTS = [("total gain", "spectral+complexity", "spectral"),
             ("gain from spectrum-matched surrogate", "spectral+surrogate", "spectral"),
             ("PRIMARY: beyond the spectrum", "spectral+complexity", "spectral+surrogate"),
             ("residual gain", "spectral+residual", "spectral")]
MIN_SUBJECTS = 10


def models(seed=0):
    return {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
            "boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)}


def out_of_fold(X, y, groups, model):
    pred = np.full(len(y), -1)
    for tr, te in GroupKFold(min(10, len(np.unique(groups)))).split(X, y, groups):
        assert not set(groups[tr]) & set(groups[te])
        pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
    return pred


def load_features(folder, exclude=()):
    """Read a finished feature folder. Drops excluded people, then epochs with any invalid feature."""
    folder = Path(folder)
    if not (folder / "complete.csv").exists():
        raise SystemExit(f"{folder}: features are not finished (no complete.csv)")
    names = pd.read_csv(folder / "complete.csv").recording
    files = {f.stem for f in folder.glob("*.csv")} - {"complete"}
    if files != set(names):
        raise SystemExit(f"{folder}: files differ from complete.csv: {sorted(files ^ set(names))}")
    df = pd.concat([pd.read_csv(folder / f"{f}.csv", dtype={"subject": str, "night": str}).assign(recording=f)
                    for f in sorted(names)], ignore_index=True)
    unknown = set(exclude) - set(df.subject)
    if unknown:
        raise SystemExit(f"--exclude names people who are not in the data: {sorted(unknown)}")
    df = df[~df.subject.isin(exclude)].reset_index(drop=True)
    ok = np.isfinite(df[[c for c in df if "__" in c]].to_numpy(float)).all(axis=1)
    dropped = df[~ok].groupby(["subject", "night"]).size().rename("invalid_epochs").reset_index()
    return df[ok].reset_index(drop=True), dropped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="results/features")
    p.add_argument("--out", default="results")
    p.add_argument("--exclude", nargs="*", default=[], help="people to leave out, e.g. 00 01 02")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, dropped = load_features(a.features, a.exclude)
    dropped.to_csv(out / "invalid_epochs.csv", index=False)
    pd.read_csv(Path(a.features) / "complete.csv").to_csv(out / "recordings.csv", index=False)
    y, g = df.stage.to_numpy(), df.subject.to_numpy()
    n = len(np.unique(g))
    pd.crosstab(df.subject, df.stage.map(dict(enumerate(NAMES)))).to_csv(out / "dataset.csv")
    rows, stage_rows = [], []
    for name, prefixes in SETS.items():
        X = df[[c for c in df if c.split("__")[0] in prefixes]].to_numpy()
        for mname, model in models().items():
            pred = out_of_fold(X, y, g, model)
            for s in np.unique(g):
                i = g == s
                rows.append(dict(features=name, model=mname, subject=s,
                                 kappa=cohen_kappa_score(y[i], pred[i]),
                                 macro_f1=f1_score(y[i], pred[i], average="macro", labels=np.unique(y[i])),
                                 accuracy=accuracy_score(y[i], pred[i])))
            for k, f in zip(NAMES, f1_score(y, pred, average=None, labels=range(5))):
                stage_rows.append(dict(features=name, model=mname, stage=k, pooled_f1=f))
    r = pd.DataFrame(rows); r.to_csv(out / "per_subject.csv", index=False)
    pd.DataFrame(stage_rows).to_csv(out / "per_stage.csv", index=False)
    summary = r.groupby(["model", "features"])[["kappa", "macro_f1", "accuracy"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]; summary.to_csv(out / "summary.csv")
    rng, tests = np.random.default_rng(0), []
    for mname in models():
        for metric in ("kappa", "macro_f1"):
            t = r[r.model == mname].pivot(index="subject", columns="features", values=metric)
            for label, hi, lo in CONTRASTS:
                d = (t[hi] - t[lo]).to_numpy()
                e = dict(model=mname, metric=metric, contrast=label, n_subjects=n, mean_diff=d.mean(),
                         subjects_improved=int((d > 0).sum()))
                if n >= MIN_SUBJECTS:                          # no inferential statistics on a pilot
                    b = rng.choice(d, (10000, n)).mean(axis=1)
                    e |= dict(ci_low=np.percentile(b, 2.5), ci_high=np.percentile(b, 97.5),
                              p=wilcoxon(d).pvalue)
                tests.append(e)
    tests = pd.DataFrame(tests); tests.to_csv(out / "contrasts.csv", index=False)
    print(f"{n} subjects, {len(df)} epochs, {100 * (y == 0).mean():.0f}% wake\n")
    print(summary.round(3).to_string(), "\n"); print(tests.round(4).to_string(index=False))
    if n < MIN_SUBJECTS:
        print(f"\nPILOT ONLY: {n} subjects, so no p-values or confidence intervals are reported.")


if __name__ == "__main__":
    main()
