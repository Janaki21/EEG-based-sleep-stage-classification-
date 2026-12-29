# Do EEG complexity features add anything beyond the power spectrum in sleep staging?

## Question
Entropy, fractal and Lempel-Ziv features often improve sleep staging. They also depend
strongly on the power spectrum. Is the improvement new information, or the spectrum in
another form?

## Method
1. For each 30-s epoch, make IAAFT surrogates: same amplitude values, near-identical
   power spectrum, everything else randomised.
2. Compute the same complexity features on the real epoch and on a surrogate.
3. Compare subject-independent staging with spectral + real complexity against
   spectral + surrogate complexity. Only information outside the spectrum can separate them.

**Primary contrast:** Cohen's kappa, logistic regression, `spectral+complexity` minus
`spectral+surrogate`, one value per held-out subject, two-sided Wilcoxon test.
Everything else is secondary. This was fixed before any run beyond the 3-subject pilot.

## Closest prior work
- Miskovic et al. (2019), *Human Brain Mapping*: entropy and spectral slope overlap across sleep; group level, not classification.
- Höhn et al. (2024), *eNeuro*: broadband slope and Lempel-Ziv complexity are largely redundant; no surrogate control found.
- van der Donckt et al. (arXiv 2207.07753): strong feature-based staging with complexity features; no ablation of them.
- Montoya et al. (2026, arXiv 2610.23231): Lempel-Ziv complexity closely follows the autocorrelation function in simulated and resting EEG; no sleep staging and no surrogate control in the abstract. Our result agrees for this feature: added alone, Lempel-Ziv gave no significant gain over its surrogate.
- arXiv 2606.08583: aperiodic reliance of deep EEG models; no complexity features.

We did not find a study using spectrum-matched surrogates to measure the added value of
complexity features in subject-independent staging. Recheck this before submission.

## Results
The confirmatory results are in `RESULTS.md`, generated from `results/` by `report.py`.

## Pilot (3 people, 1 night each, 2,969 epochs; no inference possible)
| Logistic regression | Kappa | Macro F1 |
|---|---|---|
| Spectral | 0.660 | 0.665 |
| Spectral + surrogate complexity | 0.677 | 0.675 |
| Spectral + complexity | 0.727 | 0.728 |

## Run
```bash
./run_all.sh 78        # whole study: about 24 GB of downloads and several hours
```
The confirmatory analysis and its exclusions are fixed in `PROTOCOL.md`. Interrupted runs resume. All reported numbers are written to `results/`.

## Limits
- Surrogates also remove brief events (spindles, K-complexes) and within-epoch change, so a gain
  means "beyond the spectrum", not proof of nonlinear or chaotic dynamics.
- One channel, healthy adults, no use of neighbouring epochs.
- Nights are grouped by person, never split between training and test.
