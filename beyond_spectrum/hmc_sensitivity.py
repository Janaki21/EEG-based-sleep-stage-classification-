"""Protocol sensitivity check: the HMC primary contrast without recordings flagged for spectrum error."""
import pandas as pd
from evaluate import load_features
from robustness import contrast


def main():
    qc = pd.read_csv("results/hmc/recordings.csv")
    bad = list(qc.recording[qc.flagged])
    df, _ = load_features("results/hmc/features", bad)
    t = pd.DataFrame([dict(check="HMC without flagged recordings", removed=" ".join(bad), **contrast(df))])
    t.to_csv("results/hmc/without_flagged.csv", index=False); print(t.T)


if __name__ == "__main__":
    main()
