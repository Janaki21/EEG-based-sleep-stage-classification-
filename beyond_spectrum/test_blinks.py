"""Tests of the blink check on signals where the truth is known."""
import numpy as np
from blinks import clean_epoch, eye_moves, find_events, patch, regress_out, robust_sd, sham_windows, slow, windows
from features import complexity
from simulate_blinks import blink_train, noise, simulate
from surrogates import iaaft


def make(seed):
    r = np.random.default_rng(seed); x = noise(r, 10); b, t, _ = blink_train(r, 8)
    return r, x, b, t


def test_every_blink_is_found_and_noise_rarely_triggers():
    found, false = [], []
    for s in range(20):
        _, x, b, t = make(s); e = find_events(slow(x + b))
        found += [np.abs(e - k).min() <= 15 for k in t]; false.append(len(find_events(slow(x))))
    assert np.mean(found) > .97 and np.mean(false) < 1.5


def test_removal_recovers_the_clean_signal():
    for s in range(10):
        r, x, b, _ = make(s); y = x + b; eye = slow(b * 1.5)[None]
        out = clean_epoch(y, slow(y), eye, np.array([5.]), r)[0]["confirmed"]
        assert np.corrcoef(out, x)[0, 1] > .8 and np.abs(out - x).std() < .35 * b.std()


def test_blinks_create_a_gap_and_removal_closes_it():
    g = {}
    for s in range(12):
        for r in simulate(1000 + s): g.setdefault(r["signal"], []).append(r["gap_higuchi"])
    g = {k: np.mean(v) for k, v in g.items()}
    assert g["with blinks"] > .05 and abs(g["events removed"]) < .25 * g["with blinks"] and g["sham patches"] > .7 * g["with blinks"]
    assert abs(g["noise only"]) < .01


def test_eye_channel_decides_what_is_confirmed():
    r, x, b, t = make(3); y = x + b
    assert "confirmed" in clean_epoch(y, slow(y), slow(b)[None], np.array([5.]), r)[0]
    assert "confirmed" not in clean_epoch(y, slow(y), np.zeros((1, 3000)), np.array([5.]), r)[0]
    assert eye_moves(t[0], slow(-b)[None], np.array([5.]))                 # polarity does not matter


def test_patches_touch_only_their_windows_and_keep_fast_eeg():
    r, x, b, _ = make(4); y = x + b; s = slow(y); w = windows(find_events(s), 3000); out = patch(y, s, w)
    inside = np.zeros(3000, bool)
    for a, c in w: inside[a:c + 1] = True
    assert np.array_equal(out[~inside], y[~inside])
    spindle = 30 * np.sin(2 * np.pi * 13 * np.arange(3000) / 100)
    kept = patch(y + spindle, slow(y + spindle), w) - out
    assert np.corrcoef(kept[inside], spindle[inside])[0, 1] > .95


def test_sham_patches_match_in_number_and_length():
    r = np.random.default_rng(0)
    for _ in range(200):
        w = windows(np.sort(r.choice(3000, r.integers(1, 15), replace=False)), 3000); s = sham_windows(w, 3000, r)
        assert sorted(b - a for a, b in w) == sorted(b - a for a, b in s)
        assert s[0][0] >= 0 and s[-1][1] < 3000 and all(p[1] < q[0] for p, q in zip(s, s[1:]))


def test_regression_removes_a_true_linear_eye_signal():
    r = np.random.default_rng(0); eye = 60 * slow(r.standard_normal((2, 20000))) / .4; x = noise(r, 10); x = np.tile(x, 7)[:20000]
    assert np.sqrt(np.mean((regress_out(x + .3 * eye[0] - .2 * eye[1], eye) - x) ** 2)) < 1


def test_linear_noise_gives_no_gap_after_cleaning():
    d = []
    for s in range(20):
        r = np.random.default_rng([5, s]); x = noise(r, 10)
        y = clean_epoch(x, slow(x), np.zeros((1, 3000)), np.array([5.]), r)[0].get("all", x)
        d.append(complexity(y)["higuchi"] - complexity(iaaft(y, r))["higuchi"])
    assert abs(np.mean(d)) < .01
