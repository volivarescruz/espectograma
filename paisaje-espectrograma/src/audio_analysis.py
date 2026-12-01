"""Análisis de audio: WAV -> espectrograma (STFT con FFT) -> heightmap normalizado.

Todo el módulo usa solo NumPy/SciPy, sin depender de Blender, para poder
probarlo de forma independiente.
"""
import json
import os

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter

from config import AudioParams, to_dict


def load_wav_mono(path):
    """Lee un WAV y regresa (señal mono float en [-1, 1], frecuencia de muestreo)."""
    sample_rate, data = wavfile.read(path)
    if data.dtype == np.int16:
        signal = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        signal = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        signal = (data.astype(np.float64) - 128.0) / 128.0
    else:
        signal = data.astype(np.float64)
    if signal.ndim == 2:          # estéreo -> mono (promedio de canales)
        signal = signal.mean(axis=1)
    return signal, sample_rate


def hann_window(size):
    """Ventana de Hann periódica (la misma que usa SciPy por defecto)."""
    n = np.arange(size)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / size)


def stft_magnitude(signal, n_fft=2048, hop_length=512):
    """Calcula la magnitud de la STFT.

    Regresa una matriz de forma (n_fft // 2 + 1, n_frames): una fila por
    frecuencia y una columna por instante de tiempo.
    """
    if len(signal) < n_fft:
        signal = np.pad(signal, (0, n_fft - len(signal)))
    n_frames = 1 + (len(signal) - n_fft) // hop_length
    window = hann_window(n_fft)
    frames = np.empty((n_frames, n_fft))
    for i in range(n_frames):
        start = i * hop_length
        frames[i] = signal[start:start + n_fft] * window
    spectrum = np.fft.rfft(frames, axis=1)
    return np.abs(spectrum).T


def log_band_freqs(sample_rate, n_bands, f_min, f_max):
    """Bordes (en Hz) de n_bands bandas espaciadas en escala logarítmica."""
    f_max = min(f_max, sample_rate / 2.0)
    return np.geomspace(f_min, f_max, n_bands + 1)


def group_into_bands(magnitude, band_freqs, sample_rate, n_fft):
    """Resume la STFT en bandas logarítmicas. Regresa (n_bands, n_frames).

    Si la banda abarca uno o más bins de la FFT se promedian sus bins. En los
    graves una banda es más angosta que un bin (la FFT no tiene tanta
    resolución), así que se interpola linealmente entre los dos bins vecinos
    al centro de la banda. Así cada fila corresponde a su frecuencia real.
    """
    positions = band_freqs * n_fft / sample_rate      # frecuencia -> posición en bins
    last_bin = magnitude.shape[0] - 1
    bands = np.empty((len(band_freqs) - 1, magnitude.shape[1]))
    for b in range(len(bands)):
        low, high = positions[b], positions[b + 1]
        if high - low >= 1.0:
            start = int(round(low))
            stop = max(int(round(high)), start + 1)
            bands[b] = magnitude[start:stop].mean(axis=0)
        else:
            center = (low + high) / 2.0
            index = min(int(np.floor(center)), last_bin - 1)
            frac = center - index
            bands[b] = magnitude[index] * (1.0 - frac) + magnitude[index + 1] * frac
    return bands


def to_decibels(magnitude, floor_db=-80.0):
    """Convierte magnitud a decibeles relativos al máximo (0 dB = punto más fuerte)."""
    ref = max(magnitude.max(), 1e-12)
    db = 20.0 * np.log10(np.maximum(magnitude, 1e-12) / ref)
    return np.maximum(db, floor_db)


def apply_spectral_tilt(db, band_freqs, tilt_db_per_octave):
    """Compensa que los agudos suenan menos fuertes: suma dB según la octava de cada banda."""
    centers = np.sqrt(band_freqs[:-1] * band_freqs[1:])
    octaves = np.log2(centers / centers[0])
    return db + (tilt_db_per_octave * octaves)[:, None]


def reduce_time_axis(matrix, n_cols):
    """Reduce las columnas de tiempo a n_cols tomando el máximo de cada bloque.

    Se usa el máximo (y no el promedio) para que los golpes cortos, como un
    bombo, no se diluyan al bajar la resolución.
    """
    n_frames = matrix.shape[1]
    bounds = np.linspace(0, n_frames, n_cols + 1).astype(int)
    out = np.empty((matrix.shape[0], n_cols))
    for c in range(n_cols):
        a, b = bounds[c], max(bounds[c + 1], bounds[c] + 1)
        out[:, c] = matrix[:, a:b].max(axis=1)
    return out


def normalize_to_unit(values, low_percentile, high_percentile):
    """Lleva los valores al rango [0, 1] recortando por percentiles."""
    lo = np.percentile(values, low_percentile)
    hi = np.percentile(values, high_percentile)
    if hi - lo < 1e-9:
        return np.zeros_like(values)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def build_heightmap(audio_path, params=None):
    """Pipeline completo. Regresa (heightmap[filas=frecuencia, columnas=tiempo], metadatos)."""
    params = params or AudioParams()
    signal, sample_rate = load_wav_mono(audio_path)
    duration = len(signal) / sample_rate

    magnitude = stft_magnitude(signal, params.n_fft, params.hop_length)
    band_freqs = log_band_freqs(
        sample_rate, params.n_bands, params.f_min, params.f_max)
    bands = group_into_bands(magnitude, band_freqs, sample_rate, params.n_fft)
    db = to_decibels(bands, params.db_floor)
    db = apply_spectral_tilt(db, band_freqs, params.tilt_db_per_octave)

    n_cols = max(2, int(round(duration * params.cols_per_second)))
    db = reduce_time_axis(db, n_cols)
    heightmap = normalize_to_unit(db, params.low_percentile, params.high_percentile)
    heightmap = heightmap ** params.gamma
    if params.smooth_sigma > 0:
        heightmap = gaussian_filter(heightmap, sigma=params.smooth_sigma)
        heightmap = np.clip(heightmap, 0.0, 1.0)

    meta = {
        "audio_file": os.path.basename(audio_path),
        "sample_rate": int(sample_rate),
        "duration_s": float(duration),
        "rows": int(heightmap.shape[0]),
        "cols": int(heightmap.shape[1]),
        "band_freqs_hz": [float(f) for f in band_freqs],
        "params": to_dict(params),
    }
    return heightmap, meta


def save_heightmap(heightmap, meta, out_dir):
    """Guarda heightmap.npy y heightmap.json (formatos que Blender puede leer)."""
    os.makedirs(out_dir, exist_ok=True)
    npy_path = os.path.join(out_dir, "heightmap.npy")
    json_path = os.path.join(out_dir, "heightmap.json")
    np.save(npy_path, heightmap)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return npy_path, json_path
