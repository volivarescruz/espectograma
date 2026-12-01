import pytest

import bezier


P = [(0.0, 0.0, 0.0), (1.0, 2.0, 0.0), (3.0, 2.0, 1.0), (4.0, 0.0, 1.0)]


def test_extremos_de_la_curva():
    assert bezier.de_casteljau(*P, 0.0) == pytest.approx(P[0])
    assert bezier.de_casteljau(*P, 1.0) == pytest.approx(P[3])


def test_punto_medio_formula_conocida():
    # B(0.5) = (P0 + 3 P1 + 3 P2 + P3) / 8
    expected = tuple((a + 3 * b + 3 * c + d) / 8 for a, b, c, d in zip(*P))
    assert bezier.de_casteljau(*P, 0.5) == pytest.approx(expected)


@pytest.mark.parametrize("t", [0.0, 0.1, 0.25, 0.5, 0.8, 1.0])
def test_casteljau_igual_a_bernstein(t):
    assert bezier.de_casteljau(*P, t) == pytest.approx(bezier.bernstein(*P, t))


def test_la_curva_pasa_por_los_waypoints():
    way = [(0, 0, 0), (2, 1, 3), (5, -1, 2), (9, 2, 4)]
    handles = bezier.handles_from_waypoints(way)
    samples = bezier.sample_path(way, handles, 10)
    for point in way:
        assert any(sum((a - b) ** 2 for a, b in zip(point, s)) < 1e-18 for s in samples)
    assert len(samples) == 10 * (len(way) - 1) + 1


def test_handles_son_simetricos_respecto_al_punto():
    way = [(0, 0, 0), (2, 1, 3), (5, -1, 2)]
    for point, (left, right) in zip(way, bezier.handles_from_waypoints(way)):
        mid = tuple((a + b) / 2 for a, b in zip(left, right))
        assert mid == pytest.approx(point)
