import numpy as np
from evaluate import out_of_fold, models
from features import complexity, spectral
from surrogates import iaaft, spectrum_error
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
