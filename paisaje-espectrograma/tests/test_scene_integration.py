"""Prueba de integración: construye la escena en Blender y verifica sus elementos."""
import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import blender_scene as bs  # noqa: E402
import bezier  # noqa: E402
from config import SceneParams  # noqa: E402


@pytest.fixture()
def escena():
    bs.clear_scene()
    params = SceneParams()
    heightmap = np.random.default_rng(5).random((8, 20))
    terrain = bs.create_terrain(heightmap, params)
    length = 20 * params.cell_x
    playhead = bs.create_playhead(length, 48)
    path = bs.create_camera_path(bs.camera_waypoints(length))
    camera = bs.create_camera(path, playhead, 48, params)
    bs.setup_three_point_lighting(playhead, params)
    return terrain, playhead, path, camera, params


def test_terreno_tiene_los_vertices_esperados(escena):
    terrain, _, _, _, params = escena
    rows, cols = 8 + 2 * params.margin_rows, 20 + 2 * params.margin_cols
    assert len(terrain.data.vertices) == rows * cols


def test_terreno_tiene_subdivision_y_material(escena):
    terrain, *_ = escena
    assert terrain.modifiers["Subdivision"].render_levels == 2
    assert terrain.data.materials[0].name == "MaterialAltura"


def test_hay_tres_luces_de_colores_distintos(escena):
    lights = [o for o in bpy.data.objects if o.type == "LIGHT"]
    assert len(lights) == 3
    assert len({tuple(round(c, 2) for c in l.data.color) for l in lights}) == 3


def test_curva_de_camara_pasa_por_los_waypoints(escena):
    _, _, path, _, _ = escena
    waypoints = bs.camera_waypoints(20 * SceneParams().cell_x)
    points = path.data.splines[0].bezier_points
    assert len(points) == len(waypoints)
    for point, wp in zip(points, waypoints):
        assert tuple(point.co) == pytest.approx(wp, abs=1e-4)


def test_camara_se_mueve_a_lo_largo_de_la_curva(escena):
    _, _, _, camera, _ = escena
    scene = bpy.context.scene
    scene.frame_set(1)
    start = camera.matrix_world.translation.copy()
    scene.frame_set(48)
    end = camera.matrix_world.translation.copy()
    assert (end - start).length > 5.0


def test_cabezal_avanza_linealmente(escena):
    _, playhead, *_ = escena
    scene = bpy.context.scene
    xs = []
    for frame in (1, 13, 25, 37, 48):
        scene.frame_set(frame)
        xs.append(playhead.location.x)
    diffs = np.diff(xs) / np.diff([1, 13, 25, 37, 48])
    assert diffs == pytest.approx([diffs[0]] * 4, rel=1e-3)
