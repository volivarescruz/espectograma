"""Parámetros configurables del proyecto (análisis de audio y escena 3D)."""
from dataclasses import dataclass, asdict


@dataclass
class AudioParams:
    """Parámetros del análisis de audio (espectrograma y heightmap)."""
    n_fft: int = 2048              # tamaño de la ventana de la FFT (muestras)
    hop_length: int = 512          # salto entre ventanas (muestras)
    n_bands: int = 64              # filas del heightmap (bandas de frecuencia)
    f_min: float = 40.0            # frecuencia mínima analizada (Hz)
    f_max: float = 16000.0         # frecuencia máxima analizada (Hz)
    cols_per_second: int = 6       # columnas del heightmap por segundo de audio
    tilt_db_per_octave: float = 3.0  # compensación de agudos (dB por octava)
    db_floor: float = -80.0        # piso de decibeles
    low_percentile: float = 5.0    # percentil que se manda a altura 0
    high_percentile: float = 99.5  # percentil que se manda a altura 1
    gamma: float = 1.8             # >1 aumenta el contraste (valles más hondos, picos más marcados)
    smooth_sigma: float = 0.8      # suavizado gaussiano del heightmap


@dataclass
class SceneParams:
    """Parámetros de la escena 3D en Blender."""
    cell_x: float = 0.5            # separación entre columnas (eje X = tiempo)
    cell_y: float = 0.6            # separación entre filas (eje Y = frecuencia)
    height_scale: float = 9.0      # altura máxima del terreno (unidades Blender)
    margin_cols: int = 24          # columnas de relleno antes y después de la pista
    margin_rows: int = 10          # filas de relleno a cada lado
    water_level: float = 0.10      # nivel del agua (fracción de height_scale)
    subdiv_viewport: int = 1       # nivel de subdivisión en el visor
    subdiv_render: int = 2         # nivel de subdivisión al renderizar
    camera_lens_mm: float = 32.0   # distancia focal de la cámara
    key_color: tuple = (1.0, 0.82, 0.62)    # luz clave (cálida)
    fill_color: tuple = (0.45, 0.62, 1.0)   # luz de relleno (fría)
    rim_color: tuple = (1.0, 0.35, 0.75)    # luz de contorno (magenta)
    key_energy: float = 1100.0
    fill_energy: float = 380.0
    rim_energy: float = 1100.0


def to_dict(params):
    """Convierte un dataclass de parámetros a diccionario (para guardarlo en JSON)."""
    return asdict(params)
