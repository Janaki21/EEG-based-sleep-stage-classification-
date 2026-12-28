"""Step 4: is the gain linked to slow change within an epoch? Which stages and features carry it?"""
from pathlib import Path
import pandas as pd
from analysis import PILOT, columns, compare, holm, kappa_by_person, predict, stage_f1_by_person
from data import NAMES
from evaluate import load_features

OUT = Path("results/mechanism")
FEATURES = ["sampen", "apen", "permen", "higuchi", "lzc"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, _ = load_features("results/full/features", PILOT)
    w, _ = load_features("results/windowed/features", PILOT)
    key = ["recording", "epoch"]
    both = df.merge(w[key + ["stage"] + columns(w, "wind")], on=key, how="left", suffixes=("", "_w"), validate="1:1")
    ok = both[columns(both, "wind")].notna().all(axis=1)
    assert (both.stage_w[ok] == both.stage[ok]).all()
    pd.DataFrame([dict(epochs_main=len(df), epochs_used=int(ok.sum()), epochs_dropped=int((~ok).sum()))]
                 ).to_csv(OUT / "epochs.csv", index=False)
    df = both[ok].reset_index(drop=True)

    arms = {"real": "real", "surrogate": "surr", "windowed": "wind"}
    pred = {a: predict(df, columns(df, "spec", p)) for a, p in arms.items()}
    kappa = pd.DataFrame({a: kappa_by_person(df, p) for a, p in pred.items()})
    kappa.rename_axis("subject").to_csv(OUT / "per_subject_kappa.csv")
    rows = [dict(contrast="M1: real - windowed surrogate", **compare(kappa.real, kappa.windowed)),
            dict(contrast="M2: windowed surrogate - IAAFT surrogate", **compare(kappa.windowed, kappa.surrogate))]
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); t.to_csv(OUT / "contrasts.csv", index=False)
    print(t.to_string(), "\n")

    tables = []
    for lo in ("surrogate", "windowed"):
        s = pd.DataFrame([dict(contrast=f"real - {lo}", stage=n, **compare(stage_f1_by_person(df, pred["real"], k),
                               stage_f1_by_person(df, pred[lo], k))) for k, n in enumerate(NAMES)])
        s["p_holm"] = holm(s.p); tables.append(s)
    pd.concat(tables).to_csv(OUT / "by_stage.csv", index=False)
    print(pd.concat(tables).to_string(), "\n")

    spec, rows = columns(df, "spec"), []
    for f in FEATURES:
        k = {p: kappa_by_person(df, predict(df, spec + [f"{p}__{f}"])) for p in ("real", "surr")}
        rows.append(dict(feature=f, **compare(k["real"], k["surr"])))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); t.to_csv(OUT / "by_feature.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
