"""Step 5: the primary contrast under other choices. Consistency checks; p-values are not corrected."""
from pathlib import Path
import pandas as pd
from analysis import PILOT, columns, compare, kappa_by_person, predict
from evaluate import load_features

OUT = Path("results/robustness")


def contrast(df, surrogate="surr"):
    k = [kappa_by_person(df, predict(df, columns(df, "spec", p))) for p in ("real", surrogate)]
    return compare(*k)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, _ = load_features("results/full/features", PILOT)
    r = pd.read_csv("results/full/per_subject.csv", dtype={"subject": str})
    t = r[r.model == "boosting"].pivot(index="subject", columns="features", values="kappa")
    rows = [dict(check="gradient boosting", **compare(t["spectral+complexity"], t["spectral+surrogate"]))]
    pz, dropped = load_features("results/pzoz/features", PILOT)
    dropped.to_csv(OUT / "pzoz_invalid_epochs.csv", index=False)
    rows.append(dict(check="channel Pz-Oz", **contrast(pz)))
    first = df.night == df.groupby("subject").night.transform("min")
    rows.append(dict(check="one night per person", **contrast(df[first].reset_index(drop=True))))
    for d in range(1, 6):
        rows.append(dict(check=f"surrogate draw {d}" + (" (primary)" if d == 1 else ""),
                         **contrast(df, "surr" if d == 1 else f"surr{d}")))
    qc = pd.read_csv("results/full/recordings.csv")
    if qc.flagged.any():
        rows.append(dict(check="without flagged recordings", **contrast(
            df[~df.recording.isin(qc.recording[qc.flagged])].reset_index(drop=True))))
    t = pd.DataFrame(rows); t.to_csv(OUT / "contrasts.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
