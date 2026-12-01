"""Geometría del terreno a partir del heightmap (NumPy puro, sin Blender)."""
import numpy as np


def smoothstep(x):
    """Función de transición suave: 0 en x<=0 y 1 en x>=1."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def pad_and_taper(heightmap, margin_cols, margin_rows):
    """Agrega márgenes alrededor del heightmap y los baja suavemente a cero.

    Así el terreno no termina en un "muro" al inicio y al final de la canción.
    Los valores del interior (los datos reales) no se modifican.
    """
    padded = np.pad(heightmap, ((margin_rows, margin_rows), (margin_cols, margin_cols)),
                    mode="edge")
    rows, cols = padded.shape

    def envelope(size, margin):
        env = np.ones(size)
        if margin > 0:
            ramp = smoothstep(np.arange(margin) / margin)
            env[:margin] = ramp
            env[-margin:] = ramp[::-1]
        return env

    return padded * np.outer(envelope(rows, margin_rows), envelope(cols, margin_cols))


def build_grid(heightmap, cell_x, cell_y, height_scale, margin_cols=0, margin_rows=0):
    """Construye vértices y caras (cuadriláteros) de la malla.

    El eje X representa el tiempo y el eje Y la frecuencia. El dato de la
    columna 0 del heightmap original queda en x = 0 y el terreno se centra
    en y = 0. Regresa (vertices[N, 3], caras[M, 4]).
    """
    rows, cols = heightmap.shape
    xs = (np.arange(cols) - margin_cols) * cell_x
    ys = (np.arange(rows) - rows / 2.0 + 0.5) * cell_y
    grid_x, grid_y = np.meshgrid(xs, ys)
    vertices = np.column_stack([grid_x.ravel(), grid_y.ravel(),
                                (heightmap * height_scale).ravel()])
    faces = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            i = r * cols + c
            faces.append((i, i + 1, i + cols + 1, i + cols))
    return vertices, np.array(faces, dtype=np.int64)
