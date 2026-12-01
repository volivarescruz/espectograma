"""Genera con Blender las imágenes de evidencia que se usan en el documento técnico.

Uso: python tools/make_blender_figures.py --heightmap output/heightmap.npy
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import blender_scene as bs  # noqa: E402
from config import SceneParams  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "figures")


def render(path, engine, width, height, samples=48):
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.image_settings.file_format = "PNG"
    if engine == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
    scene.render.filepath = os.path.abspath(os.path.join(OUT, path))
    bpy.ops.render.render(write_still=True)
    print("OK", path, flush=True)


def full_scene(heightmap, params, length, frames=960):
    bs.clear_scene()
    terrain = bs.create_terrain(heightmap, params)
    bs.create_ocean(params, length)
    bs.setup_world()
    playhead = bs.create_playhead(length, frames)
    bs.setup_three_point_lighting(playhead, params)
    path = bs.create_camera_path(bs.camera_waypoints(length))
    camera = bs.create_camera(path, playhead, frames, params)
    return terrain, playhead, camera


def mesh_close_up(heightmap, params, length, subdiv_level, name):
    """Acercamiento a un tramo del terreno, con material simple y la malla en alambre."""
    bs.clear_scene()
    terrain = bs.create_terrain(heightmap, params)
    terrain.modifiers["Subdivision"].levels = subdiv_level
    terrain.modifiers["Subdivision"].render_levels = subdiv_level
    terrain.data.materials.clear()
    gray = bpy.data.materials.new("Gris")
    gray.diffuse_color = (0.75, 0.78, 0.82, 1)
    terrain.data.materials.append(gray)
    wire = terrain.copy()
    wire.data = terrain.data
    wire.modifiers.clear()
    mod_sub = wire.modifiers.new("Subdivision", "SUBSURF")
    mod_sub.levels = mod_sub.render_levels = subdiv_level
    mod_wire = wire.modifiers.new("Alambre", "WIREFRAME")
    mod_wire.thickness = 0.025 if subdiv_level else 0.05
    mod_wire.use_replace = True
    dark = bpy.data.materials.new("Oscuro")
    dark.diffuse_color = (0.05, 0.05, 0.1, 1)
    wire.data = terrain.data.copy()
    wire.data.materials.clear()
    wire.data.materials.append(dark)
    bpy.context.scene.collection.objects.link(wire)
    wire.location.z = 0.01
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 35
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (44, -14, 14)
    target = bpy.data.objects.new("T", None)
    bpy.context.scene.collection.objects.link(target)
    target.location = (52, 0, 3)
    bs.look_at_constraint(cam, target)
    bpy.context.scene.camera = cam
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.render_aa = "8"
    world = bpy.data.worlds.new("W")
    world.color = (1, 1, 1)
    scene.world = world
    render(name, "BLENDER_WORKBENCH", 960, 540)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heightmap", default="output/heightmap.npy")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    heightmap = np.load(args.heightmap)
    params = SceneParams()
    length = heightmap.shape[1] * params.cell_x

    mesh_close_up(heightmap, params, length, 0, "fig_malla_sin_subdivision.png")
    mesh_close_up(heightmap, params, length, 2, "fig_malla_con_subdivision.png")

    terrain, playhead, camera = full_scene(heightmap, params, length)
    bpy.context.scene.frame_set(400)
    # se atenúa el fondo para que se note el aporte de las luces (en ambas imágenes)
    bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.15
    render("fig_render_tres_puntos.png", "CYCLES", 960, 540)

    for obj in [o for o in bpy.data.objects if o.name in ("LuzRelleno", "LuzContorno")]:
        bpy.data.objects.remove(obj)
    key = bpy.data.objects["LuzClave"]
    key.data.energy = params.key_energy * 1.5
    render("fig_render_una_luz.png", "CYCLES", 960, 540)

    print("vertices base:", len(terrain.data.vertices), "caras:", len(terrain.data.polygons))


if __name__ == "__main__":
    main()
