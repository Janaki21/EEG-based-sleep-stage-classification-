# Protocol

Written and pushed before the full dataset was downloaded. The only data seen beforehand is
the pilot: people 00, 01 and 02, one night each (`results/pilot_3_subjects/`).
Any later departure is listed under "Deviations" at the end, with its reason.

## Question
Do complexity features add information beyond the power spectrum in sleep staging?

## Data
- Sleep-EDF Expanded, Cassette set: 78 people, 153 nights listed by PhysioNet
  (people 13, 36 and 52 have one night). Channel Fpz-Cz, 0.5-35 Hz, 100 Hz, 30-s epochs,
  30 minutes of wake kept either side of sleep. Stages W, N1, N2, N3 (stages 3 and 4), REM.
- HMC Sleep Staging v1.1: 151 recordings listed by PhysioNet. Channel C4-M1, same filter,
  resampled to 100 Hz, same trimming, features and models. Each recording counts as one person.

## Exclusions
- People 00, 01 and 02 (the pilot) are left out of every confirmatory and secondary analysis,
  including the training set for the transfer test.
- Epochs scored as movement or unknown, and epochs with a flat signal (as in `data.py`).
- Epochs in which any feature is infinite or undefined. They are dropped from every feature
  set alike and counted in `invalid_epochs.csv`.
- No person is removed because of their result.
- Surrogate quality: mean relative spectrum error should be below 0.02 per recording.
  Recordings at or above 0.02 are flagged and stay in the primary test. If there are any,
  the primary contrast is repeated without them as a sensitivity check.

## Primary test
Cohen's kappa, logistic regression, `spectral+complexity` minus `spectral+surrogate`
(IAAFT, first draw), one value per held-out person, two-sided Wilcoxon signed-rank test,
alpha 0.05. Ten-fold cross-validation grouped by person: nobody is in both training and test.
The mean difference is reported with a 95% bootstrap interval over people, and the number
of people improved. It is run once, after all features are finished.

A result with p >= 0.05 is reported as null. A significant negative difference is reported
as complexity features doing worse than their surrogates.

## Secondary tests
All use logistic regression, kappa and the same people and folds unless stated.

### Mechanism (step 4)
IAAFT also removes brief events and slow change within an epoch. A second, "windowed"
surrogate keeps slow change: phases are randomised inside 5-s windows with 50% overlap, and
the windows are recombined. Recombining blurs the spectrum, so the result is then corrected
iteratively to the epoch's own amplitude values and spectrum, as in IAAFT.
It is used on real data only if simulations show that it (i) keeps a slow amplitude change that
IAAFT loses and (ii) has a spectrum error below 0.02.

- M1: `spectral+complexity` minus `spectral+windowed surrogate`: what remains when slow change is kept.
- M2: `spectral+windowed surrogate` minus `spectral+surrogate`: the part linked to slow change.
  Holm correction over M1 and M2.
- By stage: the primary contrast and M1 for one-vs-rest F1 per person, using people who have
  that stage. Holm correction over the 5 stages, separately for each contrast.
- By feature: `spectral` plus one real complexity feature minus `spectral` plus the same feature
  from the surrogate. Holm correction over the 5 features.

The windowed surrogate still removes spindles, K-complexes and other events shorter than 5 s.
M1 > 0 therefore does not by itself show nonlinear dynamics.

### Robustness (step 5)
The primary contrast repeated with (a) gradient boosting, (b) channel Pz-Oz, (c) one night per
person (the first available), (d) each of 5 independent surrogate draws, the first being the
primary one. These check consistency; their p-values are not corrected and are labelled so.

### Independent repeat (step 6)
- H1: the primary test within HMC, with the same cross-validation. The result "repeats" if the
  difference has the same sign as in Sleep-EDF and p < 0.05.
- H2: train on Sleep-EDF (without the pilot), test on every HMC person, no adaptation.
  Same contrast, reported separately.

## Reporting
Every number comes from a file in `results/`. Other rows written by `evaluate.py` (macro F1,
total gain, residual gain) are descriptive. The wording is "beyond the power spectrum".

## Reproducibility note
Re-running the unedited pilot code on this machine reproduces the stored pilot files except for
four rows of `per_subject.csv` (spectral+surrogate with logistic regression, spectral+residual
with boosting). The code edits made for this protocol leave features and results identical to the
original code on the same machine, so the difference comes from the software or hardware used for
the pilot. Package versions for this study are in `results/environment.txt`.

## Deviations
1. **Windowed surrogate, correction step.** Changed while testing on simulated signals, before any
   surrogate of this kind was made from real data and before any confirmatory result was seen.
   The planned IAAFT-style correction met the planned spectrum criterion (error below 0.02 over every
   line of the 30-s spectrum) but erased much of the slow change, so it failed criterion (i).
   That spectrum criterion cannot separate good from bad here: independent noise with the correct
   spectrum and slow change also fails it, because single spectral lines are random.
   The correction now matches amplitude values and the 0.25-Hz spectrum used by the spectral features,
   and criterion (ii) is an error below 0.02 at that resolution. A third criterion was added:
   (iii) when a signal contains only slow change, the sample entropy gap between signal and surrogate
   must be much smaller than with IAAFT. Evidence: `results/simulation/`.
   The primary test and its IAAFT surrogate are unchanged.
2. **Download source.** physionet.org was too slow, so files come from PhysioNet's own S3 mirror
   (`fetch.py`). Every file is checked against the SHA-256 list on physionet.org.

## Exploratory addendum: artifacts
Added after the confirmatory results were known, because the gain was found mainly in Wake.
**This is exploratory, not confirmatory.** The rules below were pushed before any classification
result with them was computed. Only the share of epochs removed per stage had been looked at.

Measures per epoch come from the EEG channel, one eye channel (EOG) and chin muscle (EMG)
(`artifact_measures.py`); they use no stage labels. "EMG burst" is the highest 1-s EMG level
divided by that recording's median EMG level.

The primary contrast (kappa) and Wake F1, logistic regression, in Sleep-EDF and HMC:
- **All epochs:** the reference.
- **Light cleaning:** drop epochs with EEG peak > 150 uV or EMG burst > 5.
- **Strict cleaning:** drop epochs with EEG peak > 150 uV, EOG peak > 150 uV or EMG burst > 3.
- **Random removal:** drop as many random epochs per person and stage as strict cleaning does.
  Strict cleaning removes much of Wake, which could shrink the gain by itself; this is its control.
- **Adjusted:** all epochs, with the artifact measures added as features to both arms.

Epochs are dropped from training and test. Reading, fixed in advance:
- The gain "survives" in a dataset if kappa is positive with p < 0.05 under both strict cleaning and adjustment.
- Artifacts "contribute" if the gain is smaller under strict cleaning than under random removal
  (paired over people, p < 0.05), in kappa or Wake F1.
- p-values are not corrected for the number of checks.

## Second exploratory addendum: blinks, per-epoch spectrum error, null calibration
Written after an outside review of the results and pushed before any staging result below was computed.
**Exploratory, not confirmatory.** Seen beforehand: simulations, event rates per stage and the share of
epochs with high spectrum error. All use the primary contrast (kappa) and Wake F1, logistic regression, both datasets.

**Why not EOG regression alone.** The review suggested it. Regression only removes eye signal that reaches the
EEG as a fixed scaled copy. In sample recordings the EEG and eye channels were almost linearly unrelated, so it
removed next to nothing, while a known injected eye signal was recovered. A gain "surviving" it would mean nothing.
What it would remove is measured in every recording (`results/blinks/regression.csv`), but it is not used as a check.

**Event removal** (`blinks.py`). A brief slow deflection (50-400 ms wide) that exceeds 40 uV and 6 robust SDs of its own epoch is an event.
Its slow part is replaced by a straight line within 300 ms either side; EEG above 8 Hz is kept. No stage labels are used.
Real features, surrogates and spectral features are all recomputed from the cleaned epoch.
- *Eye-confirmed events removed:* only events with an eye-channel swing within 200 ms, of any size ratio or sign.
- *Sham patches:* as many patches of the same length at random places in the same epochs. Control for patching itself.
- *All brief events removed:* whatever their origin, brain events such as K-complexes included.

**Spectrum error per epoch.** The 0.02 limit was a recording average. *High-error epochs dropped* removes every epoch
at or above 0.02; *random epochs dropped* removes as many per person and stage, as its control.

**Null calibration.** Surrogate draws 2-5 minus draw 1, each added to the spectral features. Both arms are surrogates,
so any consistent gain would show a fault in the method.

Reading, fixed in advance:
- The gain survives a check in a dataset if the kappa difference is positive with p < 0.05.
- Eye-confirmed events contribute if the gain after sham patches exceeds the gain after their removal (paired, p < 0.05).
- If the gain survives removal of eye-confirmed events but not of all brief events, it depends on brief events of unproven origin.
- High-error epochs contribute if the gain after the random drop exceeds the gain after dropping them (paired, p < 0.05).
- p-values are not corrected. Sleep-EDF has only a horizontal eye channel, so vertical blinks can go unconfirmed there;
  "all brief events removed" covers them.

## Timeline of commits
Git shows that this protocol came before the full data and the primary result, and that each addendum came before its
results. It does not show the order of steps 4 to 6: those analyses ran one after another on 28 December 2026 and their
results were committed together at 18:01, although the task was to commit after each step. Their code was committed at 11:12 that
day, before any of the results, except `hmc_sensitivity.py`, which was added at 18:01 with the results it produced.
