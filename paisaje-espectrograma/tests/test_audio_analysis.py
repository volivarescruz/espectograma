import numpy as np
import pytest
from scipy import signal as sp_signal

import audio_analysis as aa
import demo_audio

SR = 44100


def sine(freq, seconds=1.0):
    t = np.arange(int(seconds * SR)) / SR
    return np.sin(2 * np.pi * freq * t)


def test_stft_detecta_frecuencia_de_un_seno():
    magnitude = aa.stft_magnitude(sine(1000.0), 2048, 512)
    peak_bin = magnitude.mean(axis=1).argmax()
    assert abs(peak_bin * SR / 2048 - 1000.0) < SR / 2048


def test_stft_coincide_con_scipy():
    x = np.random.default_rng(1).standard_normal(SR)
    mine = aa.stft_magnitude(x, 1024, 256)
    _, _, ref = sp_signal.stft(x, nperseg=1024, noverlap=768, window="hann",
                               boundary=None, padded=False, detrend=False)
    ref = np.abs(ref) * 1024 / 2          # SciPy normaliza por la suma de la ventana
    n = min(mine.shape[1], ref.shape[1])
    assert np.allclose(mine[:, :n], ref[:, :n], rtol=1e-6, atol=1e-6)


def test_bandas_logaritmicas_son_crecientes():
    freqs = aa.log_band_freqs(SR, 64, 40.0, 16000.0)
    assert len(freqs) == 65
    assert np.all(np.diff(freqs) > 0)
    assert freqs[0] == pytest.approx(40.0) and freqs[-1] == pytest.approx(16000.0)
    ratios = freqs[1:] / freqs[:-1]
    assert ratios == pytest.approx([ratios[0]] * 64)      # misma proporción en cada banda


@pytest.mark.parametrize("freq", [60, 100, 200, 500, 2000, 8000])
def test_cada_tono_cae_en_su_banda_correcta(freq):
    """Un tono puro debe producir el máximo en la banda cuyo rango contiene su frecuencia."""
    freqs = aa.log_band_freqs(SR, 64, 40.0, 16000.0)
    magnitude = aa.stft_magnitude(sine(freq), 2048, 512)
    bands = aa.group_into_bands(magnitude, freqs, SR, 2048)
    best = bands.mean(axis=1).argmax()
    assert freqs[best] * 0.9 <= freq <= freqs[best + 1] * 1.1


def test_decibeles_maximo_es_cero():
    db = aa.to_decibels(np.array([[1.0, 0.1], [0.01, 0.0]]))
    assert db.max() == pytest.approx(0.0)
    assert db[0, 1] == pytest.approx(-20.0)
    assert db.min() >= -80.0


def test_reduce_time_axis_conserva_picos():
    m = np.zeros((2, 100))
    m[0, 37] = 5.0
    out = aa.reduce_time_axis(m, 10)
    assert out.shape == (2, 10) and out.max() == 5.0


def test_normalize_rango_0_1():
    out = aa.normalize_to_unit(np.linspace(-50, 0, 1000), 5, 99.5)
    assert out.min() == 0.0 and out.max() == 1.0


def test_heightmap_de_pista_demo(tmp_path):
    wav = tmp_path / "demo.wav"
    from scipy.io import wavfile
    wavfile.write(wav, SR, (demo_audio.generate(10.0) * 32767).astype(np.int16))
    heightmap, meta = aa.build_heightmap(str(wav))
    assert heightmap.shape == (64, 60)           # 64 bandas, 10 s * 6 col/s
    assert 0.0 <= heightmap.min() and heightmap.max() <= 1.0
    assert meta["duration_s"] == pytest.approx(10.0, abs=0.01)


def test_silencio_y_ruido_producen_alturas_distintas():
    loud = sine(100.0, 2.0)
    signal = np.concatenate([np.zeros(SR), loud])
    mag = aa.stft_magnitude(signal, 2048, 512)
    db = aa.to_decibels(aa.group_into_bands(mag, aa.log_band_freqs(SR, 16, 40, 16000), SR, 2048))
    half = db.shape[1] // 2
    assert db[:, :half - 3].mean() < db[:, half + 3:].mean()


def test_guardar_heightmap(tmp_path):
    h = np.random.default_rng(0).random((4, 5))
    npy, js = aa.save_heightmap(h, {"x": 1}, str(tmp_path))
    assert np.array_equal(np.load(npy), h)
