"""Audio clean-up before ASR.

Two chains were tried on the call recordings:

* ``enhance``: noise reduction, 60 Hz-3 kHz band-pass, spectral gate, de-esser, median
  smoothing of the magnitude spectrogram, vocal EQ, peak normalisation and a gain boost.
* ``dynamic_denoise``: gain boost, light de-esser mix, then non-stationary noise reduction
  whose strength depends on an SNR estimate from the quietest one-second window.
"""

from typing import Any

import librosa
import noisereduce as nr
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

DE_ESS_BANDS: list[tuple[float, float, float]] = [
    (2000, 3000, 0.4),
    (3000, 5000, 0.4),
    (5000, 7000, 0.3),
]
VOCAL_EQ_BANDS: list[tuple[float, float, float]] = [
    (150, 300, 0.8),
    (300, 1000, 1.2),
    (1000, 2500, 1.5),
    (2500, 4500, 1.3),
]


def boost_volume(y: np.ndarray, boost_db: float) -> np.ndarray:
    """Multiply the signal by a gain given in dB."""
    return y * 10 ** (boost_db / 20)


def normalize_peak(y: np.ndarray, target_dbfs: float = -1.0) -> np.ndarray:
    """Scale so the absolute peak sits at ``target_dbfs``."""
    peak = np.max(np.abs(y))
    if peak == 0:
        return y
    return y * (10 ** (target_dbfs / 20) / peak)


def band_pass(y: np.ndarray, sr: int, low_hz: float = 60, high_hz: float = 3000) -> np.ndarray:
    """4th-order high-pass then 6th-order low-pass Butterworth, zero phase."""
    nyquist = sr / 2
    b, a = signal.butter(4, low_hz / nyquist, btype="high")
    y = signal.filtfilt(b, a, y)
    b, a = signal.butter(6, high_hz / nyquist, btype="low")
    return signal.filtfilt(b, a, y)


def spectral_gate(y: np.ndarray, n_fft: int = 1024, threshold_db: float = -40) -> np.ndarray:
    """Zero STFT bins quieter than ``threshold_db`` relative to the loudest bin."""
    hop = n_fft // 4
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    mag, phase = np.abs(stft), np.angle(stft)
    mag[librosa.amplitude_to_db(mag, ref=np.max) < threshold_db] = 0
    return librosa.istft(mag * np.exp(1j * phase), hop_length=hop, length=len(y))


def de_ess(y: np.ndarray, sr: int, dry_gain: float = 0.6) -> np.ndarray:
    """Mix the dry signal with band-stopped copies to soften sibilant bands."""
    nyquist = sr / 2
    out = y * dry_gain
    for low, high, gain in DE_ESS_BANDS:
        high = min(high, 0.99 * nyquist)
        b, a = signal.butter(3, [low / nyquist, high / nyquist], btype="bandstop")
        out = out + signal.filtfilt(b, a, y) * gain
    return out


def smooth_spectrum(y: np.ndarray, n_fft: int = 1024) -> np.ndarray:
    """Median-filter the magnitude spectrogram across 3 frequency bins."""
    hop = n_fft // 4
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    mag = median_filter(np.abs(stft), size=(3, 1))
    return librosa.istft(mag * np.exp(1j * np.angle(stft)), hop_length=hop, length=len(y))


def vocal_eq(y: np.ndarray, sr: int) -> np.ndarray:
    """Add or remove band-passed copies to shape the 150-4500 Hz speech range."""
    nyquist = sr / 2
    out = y.copy()
    for low, high, gain in VOCAL_EQ_BANDS:
        b, a = signal.butter(2, [low / nyquist, high / nyquist], btype="bandpass")
        out = out + (gain - 1.0) * signal.filtfilt(b, a, out)
    return out


def enhance(
    y: np.ndarray,
    sr: int,
    noise_reduction: bool = True,
    noise_params: dict[str, Any] | None = None,
    boost_db: float = 20.0,
) -> np.ndarray:
    """Full enhancement chain; returns a float32 signal clipped to [-1, 1]."""
    if noise_reduction:
        params = {
            "stationary": False,
            "prop_decrease": 0.95,
            "time_constant_s": 2.0,
            "freq_mask_smooth_hz": 1000,
            "time_mask_smooth_ms": 200,
            "thresh_n_mult_nonstationary": 3.0,
            "sigmoid_slope_nonstationary": 15,
            "n_fft": 2048,
            "win_length": 2048,
            "hop_length": 512,
        }
        params.update(noise_params or {})
        y = nr.reduce_noise(y=y, sr=sr, y_noise=y[: sr // 2], **params)
    y = band_pass(y, sr)
    y = spectral_gate(y)
    y = de_ess(y, sr)
    y = smooth_spectrum(y)
    y = vocal_eq(y, sr)
    y = boost_volume(normalize_peak(y, -1.0), boost_db)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def quietest_window(y: np.ndarray, sr: int, window_s: float = 1.0) -> np.ndarray:
    """Return the non-overlapping window with the lowest RMS, used as the noise profile."""
    win = int(window_s * sr)
    best, best_rms = y[:win], np.inf
    for start in range(0, len(y) - win, win):
        seg = y[start : start + win]
        rms = float(np.sqrt(np.mean(seg**2)))
        if rms < best_rms:
            best, best_rms = seg, rms
    return best


def estimate_snr_db(y: np.ndarray, noise: np.ndarray) -> float:
    """Signal-to-noise ratio in dB from mean powers."""
    return float(10 * np.log10(np.mean(y**2) / (np.mean(noise**2) + 1e-10)))


def dynamic_noise_params(snr_db: float) -> dict[str, Any]:
    """Stronger noise reduction for lower SNR, then relaxed to keep the voice clear."""
    if snr_db > 15:
        prop, mult, slope = 0.9, 2.5, 12
    elif snr_db > 10:
        prop, mult, slope = 0.95, 3.0, 15
    else:
        prop, mult, slope = 1.0, 3.5, 20
    return {
        "prop_decrease": min(prop, 0.95),
        "thresh_n_mult_nonstationary": max(mult, 2.0),
        "sigmoid_slope_nonstationary": min(slope, 10),
        "freq_mask_smooth_hz": 1000,
        "time_mask_smooth_ms": 200,
        "n_fft": 2048,
        "win_length": 2048,
        "hop_length": 512,
        "stationary": False,
    }


def dynamic_denoise(y: np.ndarray, sr: int, boost_db: float = 10.0) -> np.ndarray:
    """Boost, light de-ess, SNR-dependent noise reduction, then restore the input peak."""
    boosted = boost_volume(y, boost_db)
    mixed = 0.8 * boosted + 0.2 * de_ess(boosted, sr)
    noise = quietest_window(mixed, sr)
    params = dynamic_noise_params(estimate_snr_db(mixed, noise))
    out = nr.reduce_noise(y=mixed, sr=sr, y_noise=noise, **params)
    peak_in, peak_out = np.max(np.abs(y)), np.max(np.abs(out))
    if peak_out > 0:
        out = out * (peak_in / peak_out)
    return out.astype(np.float32)


def preprocess(y: np.ndarray, sr: int, method: str) -> np.ndarray:
    """Dispatch on ``method``: ``none``, ``enhance`` or ``dynamic_denoise``."""
    if method == "none":
        return y.astype(np.float32)
    if method == "enhance":
        return enhance(y, sr)
    if method == "dynamic_denoise":
        return dynamic_denoise(y, sr)
    raise ValueError(f"unknown preprocessing method: {method}")
