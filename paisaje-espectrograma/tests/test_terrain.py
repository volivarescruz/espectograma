import numpy as np
import pytest

import terrain


def test_smoothstep_extremos():
    assert terrain.smoothstep(np.array([-1.0, 0.0, 0.5, 1.0, 2.0])) == pytest.approx(
        [0.0, 0.0, 0.5, 1.0, 1.0])


def test_pad_and_taper_conserva_el_interior():
    h = np.random.default_rng(2).random((8, 12))
    padded = terrain.pad_and_taper(h, 4, 3)
    assert padded.shape == (14, 20)
    assert np.array_equal(padded[3:-3, 4:-4], h)
    assert padded[0].max() == 0.0 and padded[:, 0].max() == 0.0


def test_el_interior_no_cambia_sin_margenes():
    h = np.random.default_rng(3).random((5, 6))
    assert np.array_equal(terrain.pad_and_taper(h, 0, 0), h)


def test_build_grid_cuenta_vertices_y_caras():
    h = np.ones((4, 5))
    vertices, faces = terrain.build_grid(h, 0.5, 0.6, 9.0)
    assert vertices.shape == (20, 3)
    assert faces.shape == ((4 - 1) * (5 - 1), 4)
    assert vertices[:, 2].max() == pytest.approx(9.0)
    assert faces.max() < len(vertices)


def test_la_altura_es_proporcional_al_heightmap():
    h = np.array([[0.0, 0.5], [1.0, 0.25]])
    vertices, _ = terrain.build_grid(h, 1.0, 1.0, 10.0)
    assert sorted(vertices[:, 2]) == pytest.approx([0.0, 2.5, 5.0, 10.0])


def test_columna_cero_queda_en_x_cero():
    h = np.zeros((3, 10))
    vertices, _ = terrain.build_grid(h, 0.5, 1.0, 1.0, margin_cols=4)
    assert vertices[:, 0].min() == pytest.approx(-2.0)
    assert (vertices[:, 0] == 0.0).any()
