"""Step 7: write RESULTS.md and its figures. Every number is read from a file in results/."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, INK, MUTED, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PRIMARY = "PRIMARY: beyond the spectrum"
FEATURE = {"sampen": "Sample entropy", "apen": "Approximate entropy", "permen": "Permutation entropy",
           "higuchi": "Higuchi fractal dimension", "lzc": "Lempel-Ziv complexity"}
ALPHA = 0.05
TEXT_ONLY = False


def p_text(p): return "<0.001" if p < .001 else f"{p:.3f}"
def signed(v): return f"{v:+.4f}"


def table(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in df.to_numpy()])


def stats_rows(df, label, name):
    out = pd.DataFrame({name: df[label], "People": df.n_subjects.astype(int), "Mean difference": df.mean_diff.map(signed),
                        "95% CI": [f"{signed(a)} to {signed(b)}" for a, b in zip(df.ci_low, df.ci_high)], "p": df.p.map(p_text)})
    if "p_holm" in df: out["p (Holm)"] = df.p_holm.map(p_text)
    out["People improved"] = [f"{int(a)} of {int(b)}" for a, b in zip(df.subjects_improved, df.n_subjects)]
    return table(out)


def verdict(r, p=None):
    """positive / negative / null at alpha 0.05."""
    if (r.p if p is None else p) >= ALPHA: return "null"
    return "positive" if r.mean_diff > 0 else "negative"


def artifact_section(R, figs):
    """Exploratory addendum. The reading rules are those fixed in PROTOCOL.md."""
    if not (R / "artifacts/contrasts.csv").exists(): return "", ""
    c, rem, con = (pd.read_csv(R / f"artifacts/{f}.csv") for f in ("contrasts", "removed", "contribution"))
    lines, ok = [], {}
    for d in c.dataset.unique():
        k = c[(c.dataset == d) & (c.metric == "kappa")].set_index("check")
        v = {n: verdict(k.loc[n]) for n in ("Strict cleaning", "Adjusted")}; ok[d] = all(x == "positive" for x in v.values())
        w = con[(con.dataset == d)]; hit = [m for m, q in zip(w.metric, w.itertuples()) if verdict(q) == "positive"]
        lines.append(f"- **{d}:** the gain " + ("survives" if ok[d] else "**does not survive**") +
                     f" by the pre-set rule (strict cleaning: {v['Strict cleaning']}; adjusted: {v['Adjusted']}). Artifacts " +
                     (f"contribute to the gain in {' and '.join(hit)}." if hit else "do not measurably contribute: the gain is not significantly smaller than after random removal."))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, m in zip(axes, ("kappa", "Wake F1")):
        t = c[c.metric == m]; forest(ax, t, [f"{a}, {b.lower()}" for a, b in zip(t.dataset, t.check)],
                                     f"{m}: real minus surrogate", "Mean difference with 95% interval")
    save(fig, figs / "artifact_check.png")
    share = rem[["dataset", "rule"]].rename(columns=str.capitalize)
    for a, b in (("all_epochs", "All"), *[(x, x) for x in ("W", "N1", "N2", "N3", "REM")]): share[b] = (100 * rem[a]).map("{:.0f}%".format)
    tab = lambda m: stats_rows(c[c.metric == m].assign(label=c.dataset + ", " + c.check.str.lower()), "label", "Dataset and check")
    text = f"""## Exploratory: artifacts
Added after the main results were known, so **not confirmatory**. Rules were fixed in `PROTOCOL.md` before running.
Random removal drops as many epochs per person and stage as strict cleaning, to separate artifacts from simply losing Wake.

{chr(10).join(lines)}

Epochs removed:

{table(share)}

**Kappa**

{tab("kappa")}

**Wake F1**

{tab("Wake F1")}

**Gain after random removal minus gain after strict cleaning** (positive: artifacts contribute)

{stats_rows(con.assign(label=con.dataset + ", " + con.metric), "label", "Dataset and measure")}

![Artifact check]({figs}/artifact_check.png)

Cleaning uses simple thresholds on one eye and one muscle channel, so smaller artifacts can remain.

"""
    return text, ok


def blink_section(R, figs):
    """Second exploratory addendum. The reading rules are those fixed in PROTOCOL.md."""
    if not (R / "blinks/contrasts.csv").exists(): return "", ""
    c, con, null, ev, reg = (pd.read_csv(R / f"blinks/{f}.csv") for f in ("contrasts", "contribution", "null", "events", "regression"))
    sim = pd.read_csv(R / "simulation/blink_summary.csv").set_index("signal")
    lines, head = [], []
    says = {"positive": "survives", "null": "**does not survive**", "negative": "**reverses**"}
    for d in c.dataset.unique():
        k = c[(c.dataset == d) & (c.metric == "kappa")].set_index("check"); w = con[con.dataset == d]
        v = {n: verdict(k.loc[n]) for n in k.index}
        hit = lambda x: [q.metric for q in w[w.contrast == x].itertuples() if verdict(q) == "positive"]
        eye, high = hit("sham patches - eye-confirmed removal"), hit("random drop - high-error drop")
        e, a_, h = v["Eye-confirmed events removed"], v["All brief events removed"], v["High-error epochs dropped"]
        lines.append(f"- **{d}:** the kappa gain {says[e]} removal of eye-confirmed events, {says[a_]} removal of all brief events "
                     f"and {says[h]} dropping high-error epochs. Eye-confirmed events "
                     + (f"contribute to the gain in {' and '.join(eye)}" if eye else "do not measurably contribute") + "; high-error epochs "
                     + (f"contribute in {' and '.join(high)}." if high else "do not measurably contribute.")
                     + (" The gain therefore depends on brief events of unproven origin." if e == "positive" and a_ != "positive" else ""))
        head.append(f"in {d} it {says[e]} removal of eye-confirmed events and {says[a_]} removal of all brief events")
    odd = [f"{q.dataset}, {q.contrast}" for q in null.itertuples() if q.p < ALPHA]
    null_text = (f"None of the {len(null)} surrogate-against-surrogate comparisons is significant, as expected if the method is sound."
                 if not odd else f"{len(odd)} of {len(null)} surrogate-against-surrogate comparisons have p < 0.05 ({'; '.join(odd)}).")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m in zip(axes, ("kappa", "Wake F1")):
        t = c[c.metric == m]; forest(ax, t, [f"{x}, {y[0].lower() + y[1:]}" for x, y in zip(t.dataset, t.check)],
                                     f"{m}: real minus surrogate", "Mean difference with 95% interval")
    save(fig, figs / "blink_check.png")
    tab = lambda m: stats_rows(c[c.metric == m].assign(label=c.dataset + ", " + c.check.str[0].str.lower() + c.check.str[1:]), "label", "Dataset and check")
    evt = pd.DataFrame({"Dataset": ev.dataset, "Stage": ev.stage, "Events per epoch": ev.events.map("{:.2f}".format),
                        "Eye-confirmed": ev.eye_confirmed.map("{:.2f}".format), "Expected by chance": ev.chance_confirmed.map("{:.2f}".format)})
    g = lambda n: f"{sim.gap_higuchi[n]:+.3f}"
    changed = c[(c.metric == "kappa") & c.check.isin(["Eye-confirmed events removed", "All brief events removed", "High-error epochs dropped"])]
    ch = pd.DataFrame({"Dataset": changed.dataset, "Check": changed.check, "Epochs changed or dropped": changed.epochs_changed.map("{:,}".format)})
    text = f"""## Exploratory: blinks and spectrum error per epoch
Added after an outside review, so **not confirmatory**. Rules were fixed in `PROTOCOL.md` before running.

{chr(10).join(lines)}
- **Null calibration:** {null_text}

**Why not EOG regression.** It removes only eye signal that reaches the EEG as a fixed scaled copy. The share of Wake EEG variance it
would remove, median over recordings, is {'; '.join(f"{100 * q.median_variance_removed:.1f}% in {q.dataset}" for q in reg.itertuples())}. A gain that passes a correction\nthis weak would prove little, so it is reported here and not used as a check.

**Proof on simulated blinks.** Higuchi gap between signal and surrogate: noise only {g("noise only")}, blinks added {g("with blinks")},
events removed {g("events removed")}, sham patches {g("sham patches")}. Blinks alone can create a gap, and event removal closes most of it.

**Kappa**

{tab("kappa")}

**Wake F1**

{tab("Wake F1")}

**Paired differences between gains** (positive: the removed part contributes)

{stats_rows(con.assign(label=con.dataset + ", " + con.contrast + ", " + con.metric), "label", "Contrast")}

**Null calibration** (kappa, surrogate against surrogate)

{stats_rows(null.assign(label=null.dataset + ", " + null.contrast), "label", "Contrast")}

**Events found**, mean per epoch. "Expected by chance" pairs the same events with eye signals shifted by half an epoch:

{table(evt)}

{table(ch)}

![Blink check]({figs}/blink_check.png)

"""
    return text, "\n- Exploratory, blinks: " + "; ".join(head) + "."


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9); ax.set_axisbelow(True)


def forest(ax, df, labels, title, xlabel):
    y = range(len(df))[::-1]
    ax.grid(axis="x", color=GRID, lw=.8); ax.axvline(0, color=MUTED, lw=1.5, dashes=(6, 4))
    ax.hlines(y, df.ci_low, df.ci_high, color=BLUE, lw=2)
    ax.scatter(df.mean_diff, y, s=70, color=BLUE, edgecolor="white", lw=2, zorder=3)
    ax.set_yticks(list(y), labels, color=INK); ax.set_ylim(-.7, len(df) - .3)
    ax.set_title(title, loc="left", color=INK, fontsize=11); ax.set_xlabel(xlabel, color=MUTED, fontsize=9); style(ax)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))


def save(fig, path):
    if TEXT_ONLY: return plt.close(fig)
    fig.tight_layout(); fig.savefig(path, dpi=160, facecolor="white"); plt.close(fig)


def main():
    global TEXT_ONLY
    a = argparse.ArgumentParser(); a.add_argument("--text-only", action="store_true"); a.add_argument("--results", default="results"); a.add_argument("--out", default="RESULTS.md")
    a = a.parse_args(); TEXT_ONLY = a.text_only; R, figs = Path(a.results), Path(a.results) / "figures"; figs.mkdir(exist_ok=True)
    rd = lambda f, **k: pd.read_csv(R / f, **k)
    contrasts = {k: rd(f"{k}/contrasts.csv") for k in ("full", "hmc")}
    pick = lambda d, c: d[(d.model == "logreg") & (d.metric == "kappa") & (d.contrast == c)].iloc[0]
    main_r, hmc_r = (pick(contrasts[k], PRIMARY) for k in ("full", "hmc"))
    mech, stage, feat = (rd(f"mechanism/{f}.csv") for f in ("contrasts", "by_stage", "by_feature"))
    rob, trans, sim = rd("robustness/contrasts.csv"), rd("transfer/contrasts.csv"), rd("simulation/windowed_surrogate_summary.csv")
    feat["label"] = feat.feature.map(FEATURE); m1, m2, tr = mech.iloc[0], mech.iloc[1], trans.iloc[0]

    # figures
    kappa = {k: rd(f"{k}/per_subject.csv", dtype={"subject": str}).query("model == 'logreg'")
             .pivot(index="subject", columns="features", values="kappa") for k in ("full", "hmc")}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, k, r, name in zip(axes, ("full", "hmc"), (main_r, hmc_r), ("Sleep-EDF", "HMC")):
        d = (kappa[k]["spectral+complexity"] - kappa[k]["spectral+surrogate"]).sort_values().to_numpy()
        ax.grid(axis="y", color=GRID, lw=.8); ax.axhline(0, color=MUTED, lw=1.5, dashes=(6, 4))
        ax.scatter(range(1, len(d) + 1), d, s=22, color=BLUE, edgecolor="white", lw=.6, zorder=3)
        ax.set_title(f"{name}: {int(r.subjects_improved)} of {int(r.n_subjects)} people above zero", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("People, sorted by difference", color=MUTED, fontsize=9); style(ax)
    axes[0].set_ylabel("Kappa difference\n(real minus surrogate complexity)", color=MUTED, fontsize=9)
    save(fig, figs / "primary_by_person.png")

    rows = pd.DataFrame([main_r, *[r for _, r in rob.iterrows() if "(primary)" not in r.check], hmc_r, tr])
    names = ["Primary (Sleep-EDF)", *[c.capitalize().replace("pz-oz", "Pz-Oz") for c in rob.check if "(primary)" not in c],
             "Within HMC", "Train Sleep-EDF, test HMC"]
    fig, ax = plt.subplots(figsize=(8, .42 * len(rows) + 1.3))
    forest(ax, rows, names, "Real minus surrogate complexity, by analysis", "Mean kappa difference with 95% interval"); save(fig, figs / "all_contrasts.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
    for ax, lo, t in zip(axes, ("surrogate", "windowed"), ("By stage: real minus IAAFT", "By stage: real minus windowed")):
        s = stage[stage.contrast == f"real - {lo}"]; forest(ax, s, list(s.stage), t, "Mean F1 difference with 95% interval")
    lim = [min(x.get_xlim()[0] for x in axes[:2]), max(x.get_xlim()[1] for x in axes[:2])]
    for ax in axes[:2]: ax.set_xlim(lim)
    forest(axes[2], feat, list(feat.label), "One feature added at a time", "Mean kappa difference with 95% interval")
    save(fig, figs / "stages_and_features.png")

    flag = rd("hmc/without_flagged.csv").iloc[0] if (R / "hmc/without_flagged.csv").exists() else None
    if qc_flagged := int(rd("hmc/recordings.csv").flagged.sum()):
        assert flag is not None, "run hmc_sensitivity.py first"

    # text
    v, h = verdict(main_r), verdict(hmc_r)
    headline = {"positive": "Complexity features added information beyond the power spectrum in Sleep-EDF.",
                "null": "**The primary result is null:** no significant difference between real and surrogate complexity features in Sleep-EDF.",
                "negative": "**Complexity features did significantly worse than their surrogates in Sleep-EDF.**"}[v]
    if v == "null":
        repeat = f"There was no Sleep-EDF effect to repeat; the HMC result on its own is {h}."
    elif h == v: repeat = "The result repeats in HMC: same sign, p < 0.05."
    else: repeat = f"**The result fails to repeat in HMC** (HMC result: {h})."
    t_v = verdict(tr)
    v1, v2 = verdict(m1, m1.p_holm), verdict(m2, m2.p_holm)
    mech_text = [{"positive": "Real complexity features still did better than the windowed surrogate, so slow change does not explain the whole gain.",
                  "null": "Real complexity features did not differ significantly from the windowed surrogate, so there is no evidence of a gain beyond spectrum and slow change.",
                  "negative": "Real complexity features did worse than the windowed surrogate."}[v1],
                 {"positive": "The windowed surrogate did better than IAAFT, so part of the gain is linked to slow change within the epoch.",
                  "null": "The windowed surrogate did not differ significantly from IAAFT, so no part of the gain could be tied to slow change.",
                  "negative": "The windowed surrogate did worse than IAAFT, so slow change does not account for the gain."}[v2]]
    others = rob[~rob.check.str.contains("primary")]
    agree = sum(verdict(r) == v for _, r in others.iterrows())
    qc = {k: rd(f"{k}/recordings.csv") for k in ("full", "hmc")}
    data = []
    for k, n in (("full", "Sleep-EDF (pilot excluded)"), ("hmc", "HMC")):
        d = rd(f"{k}/dataset.csv", dtype={"subject": str}).set_index("subject"); tot = d.sum(); bad = rd(f"{k}/invalid_epochs.csv")
        data.append({"Dataset": n, "People": len(d), "Recordings with features": len(qc[k]), "Epochs analysed": f"{int(tot.sum()):,}",
                     **{s: f"{100 * tot[s] / tot.sum():.1f}%" for s in ("W", "N1", "N2", "N3", "REM")},
                     "Invalid epochs dropped": int(bad.invalid_epochs.sum()) if len(bad) else 0})
    q = [f"{n}: mean spectrum error per recording {qc[k].mean_spectrum_error.mean():.4f}, highest {qc[k].mean_spectrum_error.max():.4f}, "
         f"{int(qc[k].flagged.sum())} of {len(qc[k])} recordings flagged (0.02 or above)" for k, n in (("full", "Sleep-EDF"), ("hmc", "HMC"))]
    def levels(k):
        s = rd(f"{k}/summary.csv").query("model == 'logreg'").set_index("features")
        return {f: f"{s.kappa_mean[f]:.3f} ({s.kappa_std[f]:.3f})" for f in ("spectral", "spectral+surrogate", "spectral+complexity")}
    ts = rd("transfer/summary.csv").set_index("features")
    lv = pd.DataFrame([{"Test data": "Sleep-EDF", **levels("full")}, {"Test data": "HMC", **levels("hmc")},
                       {"Test data": "HMC, trained on Sleep-EDF", **{f: f"{ts['mean'][f]:.3f} ({ts['std'][f]:.3f})" for f in ("spectral", "spectral+surrogate", "spectral+complexity")}}])
    head = pd.DataFrame([main_r, hmc_r, tr]); head["label"] = ["Sleep-EDF (primary)", "Within HMC", "Train Sleep-EDF, test HMC"]
    flag_text = "" if flag is None else (
        f"\n- Without the {qc_flagged} recordings flagged for spectrum error ({flag.removed}): {signed(flag.mean_diff)}, 95% CI "
        f"{signed(flag.ci_low)} to {signed(flag.ci_high)}, p {p_text(flag.p)}, {int(flag.subjects_improved)} of {int(flag.n_subjects)} improved.")
    sm = sim.assign(kind=sim.surrogate.map({"iaaft": "IAAFT", "windowed": "Windowed"}))
    sim_t = pd.DataFrame({"Signal": sm.signal, "Surrogate": sm.kind, "Late/early amplitude": sm.late_early_ratio.map("{:.2f}".format),
                          "Same, original signal": sm.signal_ratio.map("{:.2f}".format), "Spectrum error (0.25 Hz)": sm.welch_error.map("{:.3f}".format),
                          "Sample entropy gap": sm.gap_sampen.map("{:+.3f}".format)})
    k_lo, k_hi = (kappa["full"][f"spectral+{x}"].mean() for x in ("surrogate", "complexity"))
    h_lo, h_hi = (kappa["hmc"][f"spectral+{x}"].mean() for x in ("surrogate", "complexity"))
    sw = stage[stage.contrast == "real - windowed"]; w_ok = sw[(sw.p_holm < ALPHA) & (sw.mean_diff > 0)]
    shaky = w_ok[w_ok.ci_low <= 0]
    w_note = "" if shaky.empty else " For " + ", ".join(f"{q.stage} (Holm p {p_text(q.p_holm)})" for q in shaky.itertuples()) + " the interval for the mean includes zero, so this is weak evidence."
    f_ok = feat[(feat.p_holm < ALPHA) & (feat.mean_diff > 0)].label.tolist(); best = feat.loc[feat.mean_diff.idxmax()]
    st = stage[stage.contrast == "real - surrogate"]; s_ok = st[(st.p_holm < ALPHA) & (st.mean_diff > 0)].stage.tolist()
    artifacts, survives = artifact_section(R, figs)
    tested = "This study did not test that." if not artifacts else "See the exploratory sections for how far this holds."
    blinks, blink_head = blink_section(R, figs)
    wake = "" if s_ok != ["W"] else (
        "- After correction, the gain over IAAFT is significant only for Wake. Blinks, movement and muscle activity are also brief events that\n"
        "  surrogates remove, so the gain may partly reflect artifacts and not brain activity. " + tested + "\n")
    art_head = "" if not artifacts else "\n- Exploratory: after artifact cleaning and adjustment, by the pre-set rule, the kappa gain " + "; it ".join(
        f"{'survives' if o else '**does not survive**'} in {d}" for d, o in survives.items()) + "."
    listing = lambda x: ", ".join(x) if x else "none"

    Path(a.out).write_text(f"""# Results

Generated by `report.py` from the files in `{R}/`. Do not edit by hand. Plan and deviations: `PROTOCOL.md`.

**Question:** do complexity features add information beyond the power spectrum in sleep staging?

- {headline}
- **The gain is small:** kappa rises from {k_lo:.3f} to {k_hi:.3f} in Sleep-EDF ({signed(main_r.mean_diff)}) and from {h_lo:.3f} to {h_hi:.3f} in HMC ({signed(hmc_r.mean_diff)}).
- {repeat}
- Trained on Sleep-EDF and tested on HMC, the same contrast is {t_v}.{art_head}{blink_head}

Each row compares spectral + real complexity with spectral + surrogate complexity: Cohen's kappa, logistic
regression, one value per held-out person, two-sided Wilcoxon test.

{stats_rows(head, "label", "Analysis")}

![Difference for each person]({figs}/primary_by_person.png)

## Data used
{table(pd.DataFrame(data))}

People 00, 01 and 02 were the pilot. Their recordings are counted in "Recordings with features" but not analysed.

- {q[0]}.
- {q[1]}.

## Primary result
Kappa, mean over people (standard deviation), logistic regression:

{table(lv)}

## Mechanism
The windowed surrogate keeps slow change within the epoch and removes structure shorter than 5 s.

{stats_rows(mech, "contrast", "Contrast (kappa)")}

- {mech_text[0]}
- {mech_text[1]}
- The windowed surrogate also removes spindles, K-complexes and other brief events, so this step cannot
  show nonlinear dynamics. The supported wording is "beyond the power spectrum".

**By stage** (one-vs-rest F1 per person). Stages with a significant gain after Holm correction:
over IAAFT, {listing(s_ok)}; over the windowed surrogate, {listing(w_ok.stage.tolist())}.{w_note}

{stats_rows(stage.assign(label=stage.contrast.str.replace("surrogate", "IAAFT") + ", " + stage.stage), "label", "Contrast and stage")}

**By feature** (spectral plus one feature, real minus IAAFT). Significant gain after Holm correction: {listing(f_ok)}.
Largest mean difference: {best.label}.

{stats_rows(feat, "label", "Feature")}

![Gain by stage and by feature]({figs}/stages_and_features.png)

**Check on simulated signals** (linear noise with a known slow amplitude change). Averages over simulated epochs:

{table(sim_t)}

## Robustness
{agree} of {len(others)} alternative analyses give the same verdict as the primary test ({v}). These p-values are not corrected.

{stats_rows(rob.assign(label=rob.check.str.capitalize().str.replace("pz-oz", "Pz-Oz")), "label", "Check")}

![All contrasts]({figs}/all_contrasts.png)

## HMC repeat
- Within HMC: mean kappa difference {signed(hmc_r.mean_diff)}, 95% CI {signed(hmc_r.ci_low)} to {signed(hmc_r.ci_high)}, p {p_text(hmc_r.p)}, {int(hmc_r.subjects_improved)} of {int(hmc_r.n_subjects)} people improved. {repeat}{flag_text}
- Trained on {int(tr.train_people)} Sleep-EDF people, tested on HMC without adaptation: {signed(tr.mean_diff)}, 95% CI {signed(tr.ci_low)} to {signed(tr.ci_high)}, p {p_text(tr.p)}, {int(tr.subjects_improved)} of {int(tr.n_subjects)} improved.

HMC differs from Sleep-EDF in channel (C4-M1), recording equipment, scoring rules and people (clinic patients), so the
transfer test mixes all of these.

{artifacts}{blinks}## Limits
- IAAFT surrogates also remove brief events and within-epoch change. A gain means "beyond the power spectrum" only.
- IAAFT keeps each epoch's amplitude values as well as its spectrum, so information in the amplitude distribution counts
  as already explained, not as a gain.
- Surrogate features carry their own random noise. Robustness covers this with five draws, not an average over many.
- People within cross-validation share training data, so their values are not fully independent.
{wake}- One channel at a time, no use of neighbouring epochs, and simple models. Kappa is not comparable with full sleep-staging systems.
- Bootstrap intervals use random resampling, so the interval for the primary contrast can differ in the last digits between tables.
- The Wilcoxon test and the interval for the mean answer slightly different questions and can disagree when differences are skewed.
- Each HMC recording is treated as a different person.
- The windowed surrogate's correction step was changed after simulations and before use on real data (`PROTOCOL.md`, Deviations).
""")
    print(f"{a.out} written; primary: {v}; HMC: {h}; transfer: {t_v}")


if __name__ == "__main__":
    main()
