import numpy as np
from evaluate import load_features, out_of_fold, models
from features import complexity, spectral
from surrogates import iaaft, spectrum_error, welch_error, windowed_surrogate
from scipy.signal import lfilter


def gaps(make, n=12):
    out = []
    for s in range(n):
        rng = np.random.default_rng(s); x = make(rng)
        out.append(complexity(x)["sampen"] - np.mean([complexity(iaaft(x, rng))["sampen"] for _ in range(5)]))
    return np.array(out)


def test_surrogate_keeps_spectrum_and_amplitudes():
    rng = np.random.default_rng(0); x = lfilter([1], [1, -.95], rng.standard_normal(3000))
    s = iaaft(x, rng)
    assert np.allclose(np.sort(x), np.sort(s)) and spectrum_error(x, s) < .03
    assert abs(spectral(x)["ap_exponent"] - spectral(s)["ap_exponent"]) < .1


def test_negative_control_linear_noise_has_no_residual():
    d = gaps(lambda r: lfilter([1], [1, -.9], r.standard_normal(3000)))
    assert abs(d.mean()) < 3 * d.std(ddof=1) / np.sqrt(len(d))


def test_positive_control_chaos_is_detected():
    def logistic(r):
        x = np.empty(3000); x[0] = r.uniform(.1, .9)
        for i in range(1, 3000): x[i] = 3.9 * x[i - 1] * (1 - x[i - 1])
        return x
    d = gaps(logistic, 5)
    assert d.mean() < -10 * d.std(ddof=1) / np.sqrt(len(d))


def test_every_epoch_is_predicted_once():
    rng = np.random.default_rng(0); g = np.repeat(list("abcd"), 50); y = rng.integers(0, 3, 200)
    assert (out_of_fold(rng.standard_normal((200, 3)), y, g, models()["logreg"]) >= 0).all()


def ramp_epoch(rng):
    x = lfilter([1], [1, -.95], rng.standard_normal(3000))
    return x * np.linspace(.3, 1.7, 3000)


def test_windowed_surrogate_keeps_slow_change_and_iaaft_does_not():
    ratio = lambda s: s[1500:].std() / s[:1500].std()
    runs = [(ratio(x), ratio(windowed_surrogate(x, r)), ratio(iaaft(x, r)), welch_error(x, windowed_surrogate(x, r)))
            for r in map(np.random.default_rng, range(20)) for x in [ramp_epoch(r)]]
    real, windowed, plain, err = np.mean(runs, axis=0)
    assert abs(windowed - real) < .15 * real and abs(plain - 1) < .1 and err < .02


def test_windowed_surrogate_still_removes_brief_structure():
    r = np.random.default_rng(1); x = ramp_epoch(r); s = windowed_surrogate(x, r)
    assert abs(np.corrcoef(x, s)[0, 1]) < .3


def test_unfinished_features_are_refused(tmp_path):
    (tmp_path / "SC4001E.csv").write_text("subject,night\n00,1\n")
    try: load_features(tmp_path)
    except SystemExit: return
    raise AssertionError("unfinished folder was accepted")
