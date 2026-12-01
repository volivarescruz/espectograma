"""Genera con Matplotlib las gráficas y diagramas del documento técnico."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import audio_analysis as aa  # noqa: E402
import bezier  # noqa: E402
from config import AudioParams, SceneParams  # noqa: E402

OUT = os.path.join(ROOT, "docs", "figures")
AUDIO = os.path.join(ROOT, "assets", "demo_track.wav")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def box(ax, xy, w, h, text, color="#dbe7f5"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02", fc=color, ec="#2b4a6f"))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color="#2b4a6f"))


def fig_audio():
    params = AudioParams()
    signal, sr = aa.load_wav_mono(AUDIO)
    t = np.arange(len(signal)) / sr
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.plot(t, signal, lw=0.3, color="#2b4a6f")
    ax.set_xlabel("Tiempo (s)"); ax.set_ylabel("Amplitud")
    for x, lab in ((8, "entra bombo/bajo"), (16, "caja + arpegio"), (24, "breakdown"), (28, "sección final")):
        ax.axvline(x, color="#c0392b", ls="--", lw=0.8)
        ax.text(x + 0.2, 0.95, lab, fontsize=7, color="#c0392b", va="top", rotation=90)
    fig.savefig(os.path.join(OUT, "fig_forma_de_onda.png")); plt.close(fig)

    mag = aa.stft_magnitude(signal, params.n_fft, params.hop_length)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    freqs = np.arange(mag.shape[0]) * sr / params.n_fft
    db = 20 * np.log10(np.maximum(mag, 1e-9) / mag.max())
    im = ax.imshow(np.maximum(db, -80), origin="lower", aspect="auto", cmap="magma",
                   extent=[0, len(signal) / sr, 0, freqs[-1]])
    ax.set_yscale("symlog", linthresh=500); ax.set_ylim(40, 16000)
    ax.set_xlabel("Tiempo (s)"); ax.set_ylabel("Frecuencia (Hz)")
    fig.colorbar(im, label="dB (relativo al máximo)")
    fig.savefig(os.path.join(OUT, "fig_espectrograma.png")); plt.close(fig)

    heightmap, meta = aa.build_heightmap(AUDIO, params)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(heightmap, origin="lower", aspect="auto", cmap="gray",
                   extent=[0, meta["duration_s"], 0, meta["rows"]])
    ax.set_xlabel("Tiempo (s)  →  eje X del terreno"); ax.set_ylabel("Banda de frecuencia  →  eje Y")
    fig.colorbar(im, label="Altura normalizada (0 a 1)")
    fig.savefig(os.path.join(OUT, "fig_heightmap.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(heightmap.ravel(), bins=40, color="#2b4a6f")
    ax.set_xlabel("Altura normalizada"); ax.set_ylabel("Número de celdas")
    fig.savefig(os.path.join(OUT, "fig_histograma_alturas.png")); plt.close(fig)

    # efecto del parámetro gamma en un corte (fila de frecuencia media)
    base = AudioParams(gamma=1.0)
    h1, _ = aa.build_heightmap(AUDIO, base)
    fig, ax = plt.subplots(figsize=(8, 2.6))
    cols = np.arange(heightmap.shape[1]) / params.cols_per_second
    ax.plot(cols, h1[20], label="gamma = 1.0", color="#999")
    ax.plot(cols, heightmap[20], label="gamma = 1.8 (usado)", color="#c0392b")
    ax.set_xlabel("Tiempo (s)"); ax.set_ylabel("Altura (banda 20)"); ax.legend(frameon=False)
    fig.savefig(os.path.join(OUT, "fig_gamma.png")); plt.close(fig)
    return heightmap, meta, h1


def fig_bezier():
    p = [(0, 0), (1, 3), (4, 3.4), (5, 0.2)]
    t = 0.4
    a, b, c = (bezier.lerp(p[i], p[i + 1], t) for i in range(3))
    d, e = bezier.lerp(a, b, t), bezier.lerp(b, c, t)
    q = bezier.lerp(d, e, t)
    curve = np.array([bezier.de_casteljau(*p, s) for s in np.linspace(0, 1, 100)])
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(curve[:, 0], curve[:, 1], color="#c0392b", lw=2, label="Curva B(t)")
    ax.plot(*zip(*p), "o--", color="#2b4a6f", label="Puntos de control")
    ax.plot(*zip(a, b, c), "o-", color="#27ae60", ms=4, label="Nivel 1")
    ax.plot(*zip(d, e), "o-", color="#e67e22", ms=4, label="Nivel 2")
    ax.plot(*q, "ks", label="B(0.4)")
    for name, pt in zip(("P0", "P1", "P2", "P3"), p):
        ax.annotate(name, pt, textcoords="offset points", xytext=(5, 5))
    ax.legend(frameon=False, fontsize=8); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(os.path.join(OUT, "fig_de_casteljau.png")); plt.close(fig)

    params = SceneParams()
    with open(os.path.join(ROOT, "output", "heightmap.json"), encoding="utf-8") as f:
        meta = json.load(f)
    length = meta["cols"] * params.cell_x
    import blender_scene as bs
    way = bs.camera_waypoints(length)
    handles = bezier.handles_from_waypoints(way)
    samples = np.array(bezier.sample_path(way, handles, 30))
    w = np.array(way)
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True)
    axes[0].add_patch(plt.Rectangle((0, -params.cell_y * 32), length, params.cell_y * 64,
                                    fc="#e8eef5", ec="#999", label="Terreno"))
    axes[0].plot(samples[:, 0], samples[:, 1], color="#c0392b", label="Trayectoria")
    axes[0].plot(w[:, 0], w[:, 1], "ko", label="Waypoints")
    axes[0].set_ylabel("Y (m)"); axes[0].set_title("Vista superior", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
    axes[1].plot(samples[:, 0], samples[:, 2], color="#c0392b")
    axes[1].plot(w[:, 0], w[:, 2], "ko")
    axes[1].axhline(params.height_scale, color="#999", ls="--", lw=0.8)
    axes[1].text(length * 0.6, params.height_scale + 0.3, "altura máxima del terreno", fontsize=7)
    axes[1].set_ylabel("Z (m)"); axes[1].set_xlabel("X (m) = tiempo de la canción")
    axes[1].set_title("Vista lateral", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_trayectoria_camara.png")); plt.close(fig)


def fig_diagrams():
    fig, ax = plt.subplots(figsize=(9, 3.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
    items = [("Pista WAV\n(DAW)", 0.1), ("audio_analysis.py\nSTFT + FFT\nbandas log + dB", 1.9),
             ("heightmap.npy\n+ .json", 4.0), ("blender_scene.py\nmalla, material,\nluces, cámara", 5.8),
             ("Cuadros\nPNG", 7.9), ("FFmpeg\n→ MP4", 9.05)]
    widths = [1.4, 1.7, 1.5, 1.7, 0.9, 0.9]
    for (text, x), w in zip(items, widths):
        box(ax, (x, 1.0), w, 1.2, text, "#dbe7f5" if "py" in text else "#fdf0d5")
    for i in range(len(items) - 1):
        arrow(ax, (items[i][1] + widths[i] + 0.05, 1.6), (items[i + 1][1] - 0.05, 1.6))
    ax.text(5, 2.8, "Fase 1: análisis (NumPy/SciPy)", ha="center", fontsize=8, color="#2b4a6f")
    ax.text(6.9, 0.55, "Fase 2: escena y render (Blender/bpy)", ha="center", fontsize=8, color="#2b4a6f")
    fig.savefig(os.path.join(OUT, "fig_arquitectura.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    ax.add_patch(plt.Circle((1, 2.5), 0.35, fc="#fdf0d5", ec="#2b4a6f"))
    ax.plot([1, 1], [2.15, 1.3], "k"); ax.plot([0.6, 1.4], [1.9, 1.9], "k")
    ax.plot([1, 0.7], [1.3, 0.7], "k"); ax.plot([1, 1.3], [1.3, 0.7], "k")
    ax.text(1, 0.35, "Productor\n(usuario)", ha="center", fontsize=8)
    cases = ["CU-1 Proporcionar pista WAV", "CU-2 Ajustar parámetros", "CU-3 Generar heightmap",
             "CU-4 Construir escena 3D", "CU-5 Renderizar video"]
    for i, text in enumerate(cases):
        y = 4.3 - i * 0.85
        ax.add_patch(matplotlib.patches.Ellipse((6, y), 4.6, 0.7, fc="#dbe7f5", ec="#2b4a6f"))
        ax.text(6, y, text, ha="center", va="center", fontsize=8)
        ax.plot([1.4, 3.7], [2.5, y], color="#888", lw=0.8)
    fig.savefig(os.path.join(OUT, "fig_casos_de_uso.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 2.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 2.6)
    names = ["Texture Coordinate\n(Object)", "Separate XYZ\n(se toma Z)", "Map Range\n0..9 → 0..1",
             "Color Ramp\n(7 paradas)", "Principled BSDF\n(Base Color)"]
    for i, text in enumerate(names):
        box(ax, (0.1 + i * 2.0, 0.8), 1.6, 1.0, text, "#e8e0f5")
        if i:
            arrow(ax, (0.1 + i * 2.0 - 0.38, 1.3), (0.1 + i * 2.0 - 0.02, 1.3))
    fig.savefig(os.path.join(OUT, "fig_nodos_material.png")); plt.close(fig)

    stops = [(0.00, (0.02, 0.10, 0.30)), (0.10, (0.05, 0.35, 0.55)), (0.14, (0.80, 0.72, 0.48)),
             (0.22, (0.12, 0.42, 0.14)), (0.42, (0.30, 0.22, 0.12)), (0.60, (0.45, 0.43, 0.42)),
             (0.78, (0.95, 0.96, 1.00))]
    xs = np.linspace(0, 1, 400)
    cols = np.array([[np.interp(x, [s[0] for s in stops] + [1.0], [s[1][k] for s in stops] + [stops[-1][1][k]])
                      for k in range(3)] for x in xs])
    fig, ax = plt.subplots(figsize=(8, 1.3))
    ax.imshow(cols[None, :, :], aspect="auto", extent=[0, 1, 0, 1]); ax.set_yticks([])
    ax.set_xlabel("Altura normalizada (fracción de la altura máxima)")
    for pos, label in ((0.05, "agua"), (0.16, "arena"), (0.3, "vegetación"), (0.5, "roca café"),
                       (0.68, "roca gris"), (0.9, "nieve")):
        ax.text(pos, 0.5, label, ha="center", va="center", fontsize=7,
                color="white" if label in ("agua", "vegetación", "roca café") else "black")
    fig.savefig(os.path.join(OUT, "fig_paleta.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.2)); ax.set_aspect("equal"); ax.axis("off")
    ax.plot(0, 0, "ko", ms=10); ax.text(0.3, -0.35, "Cabezal\n(punto de interés)", fontsize=8)
    for name, pos, color in (("Clave", (-1.0, -1.6), "#e8a74a"), ("Relleno", (-1.4, 1.8), "#4a7be8"),
                             ("Contorno", (2.2, 0.2), "#e84aa5")):
        ax.plot(*pos, "s", color=color, ms=14)
        ax.text(pos[0], pos[1] - 0.45, name, ha="center", fontsize=9)
        arrow(ax, pos, (pos[0] * 0.15, pos[1] * 0.15))
    ax.plot(-3, -0.2, "k^", ms=10); ax.text(-3, -0.8, "Cámara", ha="center", fontsize=9)
    ax.set_xlim(-3.6, 3.2); ax.set_ylim(-2.6, 2.6)
    fig.savefig(os.path.join(OUT, "fig_esquema_luces.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2)
    ax.add_patch(plt.Rectangle((0.3, 0.6), 7.4, 2.6, fc="#e8eef5", ec="#666"))
    ax.text(4, 3.35, "Terreno (X = tiempo de la canción, Y = frecuencia)", ha="center", fontsize=8)
    xs = np.linspace(0.5, 7.5, 60)
    ax.plot(xs, 1.9 + 0.9 * np.sin(xs * 1.3), color="#c0392b", lw=2)
    ax.text(4, 0.25, "Trayectoria Bézier de la cámara (vista superior)", ha="center", fontsize=8, color="#c0392b")
    ax.plot([0.5, 7.4], [1.9, 1.9], "k--", lw=0.8); ax.text(7.5, 1.9, "Cabezal →", fontsize=8, va="center")
    ax.annotate("Boceto 1: vuelo ondulado\nsobre el terreno", (8, 3.6), fontsize=8)
    fig.savefig(os.path.join(OUT, "fig_boceto_escenario.png")); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    heightmap, meta, h1 = fig_audio()
    print("shape", heightmap.shape, "mean", heightmap.mean().round(3), "mean_gamma1", h1.mean().round(3))
    fig_bezier(); fig_diagrams(); print("figuras listas")
