"""Surrogate signals that keep an epoch's linear structure and destroy the rest."""
import numpy as np
from scipy.signal import welch


def iaaft(x, rng, n_iter=100):
    """Same amplitude distribution (exactly) and power spectrum (closely) as x."""
    amp, sorted_x = np.abs(np.fft.rfft(x)), np.sort(x)
    y, prev = rng.permutation(x), None
    for _ in range(n_iter):
        s = np.fft.rfft(y)
        z = np.fft.irfft(amp * np.exp(1j * np.angle(s)), n=len(x))
        rank = np.argsort(np.argsort(z))
        y = sorted_x[rank]
        if prev is not None and np.array_equal(rank, prev):
            break
        prev = rank
    return y


def spectrum_error(x, y):
    """Relative error between amplitude spectra; 0 is a perfect match."""
    a, b = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y))
    return float(np.sqrt(((a - b) ** 2).sum() / (a ** 2).sum()))


def _band_spectrum(x, fs):
    """Amplitude spectrum at the 0.25-Hz resolution the spectral features use, 0.5-40 Hz."""
    f, p = welch(x, fs, nperseg=4 * fs)
    m = (f >= .5) & (f <= 40)
    return f[m], np.sqrt(p[m])


def welch_error(x, y, fs=100):
    """Relative error between amplitude spectra at the resolution of the spectral features."""
    a, b = _band_spectrum(x, fs)[1], _band_spectrum(y, fs)[1]
    return float(np.sqrt(((a - b) ** 2).sum() / (a ** 2).sum()))


def windowed_surrogate(x, rng, fs=100, win_s=5, n_iter=10):
    """Randomise phases inside overlapping 5-s windows, so slow change survives.

    Square-root Hann windows with 50% overlap are applied before and after randomising, which keeps
    local power. Recombining blurs the spectrum, so x's amplitude values and its spectrum are then
    restored. The spectrum is matched at 0.25 Hz: forcing every line of the 30-s spectrum, as IAAFT
    does, erases the slow change this surrogate exists to keep (see results/simulation).
    """
    win = win_s * fs; hop, n = win // 2, len(x)
    w = np.sin(np.pi * (np.arange(win) + .5) / win)
    centred = x - x.mean()
    padded = np.pad(centred, (hop, hop + (-n) % hop), mode="reflect")
    y = np.zeros(len(padded))
    for a in range(0, len(padded) - win + 1, hop):
        s = np.fft.rfft(padded[a:a + win] * w)
        phase = rng.uniform(0, 2 * np.pi, len(s)); phase[0] = phase[-1] = 0
        y[a:a + win] += np.fft.irfft(s * np.exp(1j * phase), n=win) * w
    y, sorted_x = y[hop:hop + n], np.sort(centred)
    f, target = _band_spectrum(x, fs)
    lines = np.fft.rfftfreq(n, 1 / fs)
    for _ in range(n_iter):
        y = sorted_x[np.argsort(np.argsort(y))]
        gain = np.log((target + 1e-12) / (_band_spectrum(y, fs)[1] + 1e-12))
        y = np.fft.irfft(np.fft.rfft(y) * np.exp(np.interp(lines, f, gain)), n=n)
    return y + x.mean()
