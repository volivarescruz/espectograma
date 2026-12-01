"""Curvas Bézier cúbicas: evaluación (De Casteljau) y conversión de puntos de paso a Bézier."""


def lerp(a, b, t):
    """Interpolación lineal entre dos puntos (tuplas de cualquier dimensión)."""
    return tuple(ai + (bi - ai) * t for ai, bi in zip(a, b))


def de_casteljau(p0, p1, p2, p3, t):
    """Evalúa una Bézier cúbica en t (0..1) con el algoritmo de De Casteljau."""
    a, b, c = lerp(p0, p1, t), lerp(p1, p2, t), lerp(p2, p3, t)
    d, e = lerp(a, b, t), lerp(b, c, t)
    return lerp(d, e, t)


def bernstein(p0, p1, p2, p3, t):
    """Evalúa la misma curva con la forma polinomial de Bernstein (para verificar)."""
    u = 1.0 - t
    w = (u ** 3, 3 * u * u * t, 3 * u * t * t, t ** 3)
    return tuple(w[0] * a + w[1] * b + w[2] * c + w[3] * d
                 for a, b, c, d in zip(p0, p1, p2, p3))


def handles_from_waypoints(points):
    """Calcula los puntos de control (handles) para que la curva pase por todos los waypoints.

    Se estima una tangente por punto (diferencia centrada, tipo Catmull-Rom) y
    se convierte a Bézier con la equivalencia de Hermite: handle = P ± T / 3.
    Regresa una lista de (handle_izquierdo, handle_derecho) por cada punto.
    """
    n = len(points)
    handles = []
    for i in range(n):
        if i == 0:
            tangent = tuple(b - a for a, b in zip(points[0], points[1]))
        elif i == n - 1:
            tangent = tuple(b - a for a, b in zip(points[-2], points[-1]))
        else:
            tangent = tuple((b - a) / 2.0 for a, b in zip(points[i - 1], points[i + 1]))
        left = tuple(p - tg / 3.0 for p, tg in zip(points[i], tangent))
        right = tuple(p + tg / 3.0 for p, tg in zip(points[i], tangent))
        handles.append((left, right))
    return handles


def sample_path(points, handles, samples_per_segment=20):
    """Muestrea la curva completa (una Bézier cúbica por cada par de waypoints)."""
    samples = []
    for i in range(len(points) - 1):
        p0, p3 = points[i], points[i + 1]
        p1, p2 = handles[i][1], handles[i + 1][0]
        for s in range(samples_per_segment):
            samples.append(de_casteljau(p0, p1, p2, p3, s / samples_per_segment))
    samples.append(points[-1])
    return samples
