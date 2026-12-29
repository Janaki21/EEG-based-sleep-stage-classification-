"""Find and remove blink-like events, and measure whether EOG regression would have worked.

A blink-like event is a brief slow deflection that stands out from its own epoch. No sleep stage is used.
- confirmed: the eye channel moves at the same moment, so an eye origin is likely.
- all:       every such deflection, whatever its origin. This also removes K-complexes and other brain events.
- sham:      the same number and length of patches as `confirmed`, at random places in the same epochs.
Only the slow part (below 8 Hz) of the event is replaced, by a straight line. Faster EEG is kept.
"""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

FS = 100
MIN_UV, MIN_SD = 40.0, 6.0                    # an EEG event must exceed both, the SD being its epoch's own
EOG_UV, EOG_SD = 50.0, 4.0                    # an eye event must exceed both, the SD being the recording's
WIDTH = (5, 40)                               # samples at half height: 50-400 ms
HALF, NEAR = 30, 20                           # patch +-300 ms; eye event within +-200 ms
SOS = butter(4, 8, "low", fs=FS, output="sos")


def robust_sd(x, axis=None):
    return np.median(np.abs(x - np.median(x, axis=axis, keepdims=True)), axis=axis) / .6745


def slow(x):
    """Zero-phase low-pass at 8 Hz along the last axis."""
    return sosfiltfilt(SOS, x, axis=-1)


def find_events(epoch_slow):
    """Peaks of either sign in one epoch's slow signal."""
    height = max(MIN_UV, MIN_SD * robust_sd(epoch_slow))
    return np.sort(np.concatenate([find_peaks(s * epoch_slow, prominence=height, width=WIDTH)[0] for s in (1, -1)]))


def eye_moves(event, eog_slow, eog_sd):
    """True if any eye channel swings enough within 200 ms of the event. eog_slow: channels x samples."""
    seg = eog_slow[:, max(0, event - NEAR):event + NEAR + 1]
    return bool((np.ptp(seg, axis=1) > np.maximum(EOG_UV, EOG_SD * eog_sd)).any())


def windows(events, n):
    """Patch limits, with overlapping patches merged."""
    out = []
    for e in events:
        a, b = max(0, e - HALF), min(n - 1, e + HALF)
        if out and a <= out[-1][1]: out[-1][1] = b
        else: out.append([a, b])
    return out


def patch(x, x_slow, wins):
    """Replace the slow signal by a straight line inside each window; continuous at both ends."""
    y = x.copy()
    for a, b in wins:
        y[a:b + 1] -= x_slow[a:b + 1] - np.linspace(x_slow[a], x_slow[b], b - a + 1)
    return y


def sham_windows(wins, n, rng):
    """As many patches of the same lengths, placed at random without overlapping each other."""
    lengths = rng.permutation([b - a for a, b in wins])
    free = n - sum(l + 1 for l in lengths)
    cuts = np.sort(rng.integers(0, free + 1, len(lengths)))
    out, used = [], 0
    for c, l in zip(cuts, lengths):
        out.append([int(c + used), int(c + used + l)]); used += l + 1
    return out


def clean_epoch(x, x_slow, eog_slow, eog_sd, rng):
    """Return {variant: cleaned epoch} for the variants that change this epoch, and the event counts."""
    events = find_events(x_slow)
    confirmed = [e for e in events if eye_moves(e, eog_slow, eog_sd)]
    out = {}
    if len(events): out["all"] = patch(x, x_slow, windows(events, len(x)))
    if confirmed:
        w = windows(confirmed, len(x))
        out["confirmed"] = patch(x, x_slow, w)
        out["sham"] = patch(x, x_slow, sham_windows(w, len(x), rng))
    return out, len(events), len(confirmed)


def regress_out(eeg, eog):
    """Classic correction: subtract the EOG, scaled by least squares over periods of eye activity."""
    active = np.convolve((np.abs(eog).max(axis=0) > 75).astype(float), np.ones(41), "same") > 0
    active &= np.abs(eeg) < 400                                      # leave gross artifacts out of the fit
    if active.sum() < 200: return eeg.copy()
    e = eog[:, active]
    return eeg - np.linalg.lstsq(e.T, eeg[active], rcond=None)[0] @ eog
