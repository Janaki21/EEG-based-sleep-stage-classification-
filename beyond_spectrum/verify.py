"""Recompute the published statistics from the per-person files with separate code, and check the report.

Run: python verify.py      Needs only the files in the repository, no EEG. Exits with an error if anything disagrees.
The Wilcoxon test is written out here instead of imported, so it does not share code with the analysis.
"""
import subprocess, sys, tempfile
from math import erfc, sqrt
from pathlib import Path
import numpy as np
import pandas as pd

R, PILOT, FAILED = Path("results"), {"00", "01", "02"}, []


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name + (f"  {detail}" if detail and not ok else ""))
    if not ok: FAILED.append(name)


def signed_rank_p(d):
    """Two-sided Wilcoxon signed-rank test, normal approximation with tie correction, zeros dropped."""
    d = np.asarray(d, float); d = d[d != 0]; n = len(d); a = np.abs(d)
    order = np.argsort(a, kind="stable"); s = a[order]; rank = np.empty(n); ties = 0; i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]: j += 1
        rank[order[i:j + 1]] = (i + j) / 2 + 1; t = j - i + 1; ties += t ** 3 - t; i = j + 1
    z = (rank[d > 0].sum() - n * (n + 1) / 4) / sqrt(n * (n + 1) * (2 * n + 1) / 24 - ties / 48)
    return erfc(abs(z) / sqrt(2))


def sign_flip_p(d, runs=20000):
    """Permutation test of the mean difference: a different test with different assumptions."""
    d = np.asarray(d, float); rng = np.random.default_rng(1)
    null = np.abs((rng.choice([-1, 1], (runs, len(d))) * d).mean(axis=1))
    return (1 + (null >= abs(d.mean())).sum()) / (runs + 1)


def compare(name, d, row, tol=1e-9):
    d = np.asarray(d, float)
    ok = (abs(d.mean() - row.mean_diff) < tol and len(d) == row.n_subjects and (d > 0).sum() == row.subjects_improved
          and abs(signed_rank_p(d) - row.p) < 1e-6 and row.ci_low < d.mean() < row.ci_high)
    check(name, ok, f"mean {d.mean()} vs {row.mean_diff}, p {signed_rank_p(d)} vs {row.p}")


def csv(f): return pd.read_csv(R / f, dtype={"subject": str})


def main():
    for k, n in (("full", 75), ("hmc", 151)):
        people, rows = csv(f"{k}/per_subject.csv"), csv(f"{k}/contrasts.csv")
        check(f"{k}: {n} people, one value each", people.groupby(["model", "features"]).subject.agg(["nunique", "size"]).eq(n).all().all())
        for m in ("logreg", "boosting"):
            for metric in ("kappa", "macro_f1"):
                t = people[people.model == m].pivot(index="subject", columns="features", values=metric)
                r = rows[(rows.model == m) & (rows.metric == metric)].set_index("contrast")
                for c, hi, lo in (("PRIMARY: beyond the spectrum", "spectral+complexity", "spectral+surrogate"),
                                  ("total gain", "spectral+complexity", "spectral")):
                    compare(f"{k}: {m}, {metric}, {c}", t[hi] - t[lo], r.loc[c])
        t = people[people.model == "logreg"].pivot(index="subject", columns="features", values="kappa")
        p = sign_flip_p(t["spectral+complexity"] - t["spectral+surrogate"])
        check(f"{k}: primary contrast also significant in a sign-flip permutation test (p = {p:.5f})", p < .05)
    check("pilot people are absent from every per-person file", all(
        not PILOT & set(csv(f).query("dataset != 'HMC'").subject if "dataset" in csv(f) else csv(f).subject)
        for f in ("full/per_subject.csv", "mechanism/per_subject_kappa.csv", "artifacts/per_subject.csv", "blinks/per_subject.csv")))
    q = csv("full/recordings.csv"); names = q.recording.str[3:5]
    check("78 people and 153 nights in Sleep-EDF; 151 recordings in HMC", names.nunique() == 78 and len(q) == 153 and len(csv("hmc/recordings.csv")) == 151)

    main_k = csv("full/per_subject.csv").query("model == 'logreg'").pivot(index="subject", columns="features", values="kappa")
    m, r = csv("mechanism/per_subject_kappa.csv").set_index("subject"), csv("mechanism/contrasts.csv")
    compare("mechanism M1", m.real - m.windowed, r.iloc[0]); compare("mechanism M2", m.windowed - m.surrogate, r.iloc[1])
    check("mechanism run reproduces the primary run", np.allclose(m.real, main_k["spectral+complexity"]) and np.allclose(m.surrogate, main_k["spectral+surrogate"]))
    t = csv("transfer/per_subject_kappa.csv")
    compare("transfer to HMC", t["spectral+complexity"] - t["spectral+surrogate"], csv("transfer/contrasts.csv").iloc[0])
    for folder in ("artifacts", "blinks"):
        people, rows = csv(f"{folder}/per_subject.csv"), csv(f"{folder}/contrasts.csv")
        for _, row in rows.iterrows():
            d = people[(people.dataset == row.dataset) & (people.check == row.check) & (people.metric == row.metric)].difference
            compare(f"{folder}: {row.dataset}, {row.check}, {row.metric}", d, row)
    for f in ("mechanism/by_feature.csv", "mechanism/by_stage.csv", "mechanism/contrasts.csv"):
        t = csv(f); groups = [g for _, g in t.groupby("contrast")] if "stage" in t else [t]
        ok = True
        for g in groups:
            p = g.p.to_numpy(); m_ = len(p)      # Holm written from its definition
            want = [min(1, max(p[j] * (p >= p[j]).sum() for j in range(m_) if p[j] <= p[i])) for i in range(m_)]
            ok &= np.allclose(want, g.p_holm)
        check(f"Holm correction in {f}", ok)

    from evaluate import out_of_fold, models                    # raises an error if a person is in both sides of a fold
    rng = np.random.default_rng(0); g = np.repeat(np.arange(30), 20)
    out_of_fold(rng.standard_normal((600, 2)), rng.integers(0, 3, 600), g, models()["logreg"])
    check("cross-validation keeps each person on one side", True)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "RESULTS.md"
        subprocess.run([sys.executable, "report.py", "--out", str(out), "--text-only"], check=True, capture_output=True)
        check("RESULTS.md is exactly what the result files produce", out.read_bytes() == Path("RESULTS.md").read_bytes())
    print(f"\n{'ALL CHECKS PASSED' if not FAILED else str(len(FAILED)) + ' CHECKS FAILED: ' + '; '.join(FAILED)}")
    raise SystemExit(bool(FAILED))


if __name__ == "__main__":
    main()
