"""Genera una pista de prueba (WAV) con bombo, caja, bajo, arpegio y un breakdown.

Sirve para probar el sistema sin depender de una canción con derechos de autor.
Para el resultado final se usa la pista propia del estudiante.
"""
import argparse

import numpy as np
from scipy.io import wavfile

SAMPLE_RATE = 44100
BPM = 120


def envelope_decay(n, seconds):
    t = np.arange(n) / SAMPLE_RATE
    return np.exp(-t / seconds)


def kick(duration=0.4):
    n = int(duration * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    freq = 45 + 110 * np.exp(-t * 25)          # barrido de 155 Hz a 45 Hz
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    return np.sin(phase) * envelope_decay(n, 0.12)


def snare(rng, duration=0.25):
    n = int(duration * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    noise = rng.standard_normal(n) * envelope_decay(n, 0.06)
    tone = np.sin(2 * np.pi * 190 * t) * envelope_decay(n, 0.05)
    return 0.7 * noise + 0.5 * tone


def hihat(rng, duration=0.06):
    n = int(duration * SAMPLE_RATE)
    noise = np.diff(rng.standard_normal(n + 1))  # diferencia = filtro pasa altas
    return noise * envelope_decay(n, 0.015)


def tone(freq, duration, harmonics=(1.0, 0.5, 0.25)):
    n = int(duration * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    wave = sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(harmonics))
    return wave * envelope_decay(n, duration * 0.5)


def add(track, sound, start_s, gain):
    start = int(start_s * SAMPLE_RATE)
    end = min(len(track), start + len(sound))
    if start < len(track):
        track[start:end] += gain * sound[:end - start]


def midi_to_hz(note):
    return 440.0 * 2 ** ((note - 69) / 12)


def generate(duration_s=40.0, seed=7):
    rng = np.random.default_rng(seed)
    track = np.zeros(int(duration_s * SAMPLE_RATE))
    beat = 60.0 / BPM
    n_beats = int(duration_s / beat)
    bass_notes = [33, 29, 36, 31]          # A1, F1, C2, G1
    arp_notes = [69, 72, 76, 72]           # La menor
    k, s, h = kick(), snare(rng), hihat(rng)

    for b in range(n_beats):
        t = b * beat
        section_breakdown = 24 <= t < 28
        section_intro = t < 8
        section_full = t >= 28
        if not section_breakdown:
            if not section_intro:
                add(track, k, t, 1.0 if not section_full else 1.2)
            if b % 2 == 1 and t >= 16:
                add(track, s, t, 0.8)
            for sub in range(2):
                add(track, h, t + sub * beat / 2, 0.25)
            if t >= 8:
                add(track, tone(midi_to_hz(bass_notes[(b // 4) % 4]), beat, (1.0, 0.3)),
                    t, 0.7)
        if t >= 16 or section_breakdown:
            for sub in range(4):
                note = arp_notes[(b * 4 + sub) % 4] + (12 if section_full else 0)
                add(track, tone(midi_to_hz(note), beat / 4), t + sub * beat / 4,
                    0.18 if not section_breakdown else 0.12)
        if b % 8 == 0:   # acorde largo de fondo
            pad = sum(tone(midi_to_hz(n), 8 * beat, (1.0, 0.2)) for n in (57, 60, 64))
            add(track, pad, t, 0.12)

    fade = int(2.0 * SAMPLE_RATE)
    track[-fade:] *= np.linspace(1.0, 0.0, fade)
    track = 0.9 * track / np.max(np.abs(track))
    return track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="assets/demo_track.wav")
    parser.add_argument("--duration", type=float, default=40.0)
    args = parser.parse_args()
    track = generate(args.duration)
    wavfile.write(args.out, SAMPLE_RATE, (track * 32767).astype(np.int16))
    print(f"Pista de prueba guardada en {args.out} ({args.duration:.0f} s)")


if __name__ == "__main__":
    main()
