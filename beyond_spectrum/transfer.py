"""Step 6, second part: train on Sleep-EDF (without the pilot), test on every HMC person."""
from pathlib import Path
import pandas as pd
from analysis import PILOT, columns, compare, kappa_by_person
from evaluate import load_features, models

OUT = Path("results/transfer")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, _ = load_features("results/full/features", PILOT)
    test, _ = load_features("results/hmc/features")
    assert not set(train.subject) & set(test.subject)
    k = {}
    for name, prefixes in {"spectral": ["spec"], "spectral+complexity": ["spec", "real"],
                           "spectral+surrogate": ["spec", "surr"]}.items():
        c = columns(train, *prefixes)
        k[name] = kappa_by_person(test, models()["logreg"].fit(train[c].to_numpy(), train.stage).predict(test[c].to_numpy()))
    k = pd.DataFrame(k); k.rename_axis("subject").to_csv(OUT / "per_subject_kappa.csv")
    k.agg(["mean", "std"]).T.rename_axis("features").to_csv(OUT / "summary.csv")
    t = pd.DataFrame([dict(contrast="spectral+complexity - spectral+surrogate", train_people=train.subject.nunique(),
                           **compare(k["spectral+complexity"], k["spectral+surrogate"]))])
    t.to_csv(OUT / "contrasts.csv", index=False)
    print(k.mean(), "\n", t.T)


if __name__ == "__main__":
    main()
