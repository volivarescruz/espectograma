"""Construye y renderiza la escena 3D en Blender a partir de un heightmap.

Uso con Blender instalado:
    blender --background --python src/blender_scene.py -- --heightmap output/heightmap.npy

Uso con el módulo pip `bpy`:
    python src/blender_scene.py --heightmap output/heightmap.npy
"""
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bezier import handles_from_waypoints  # noqa: E402
from config import SceneParams  # noqa: E402
from terrain import build_grid, pad_and_taper  # noqa: E402


# ----------------------------------------------------------------- utilidades
def clear_scene():
    """Deja Blender con una escena vacía."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def look_at_constraint(obj, target):
    """Hace que `obj` apunte siempre hacia `target` (restricción Track To)."""
    constraint = obj.constraints.new("TRACK_TO")
    constraint.target = target
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"


# -------------------------------------------------------------------- terreno
def create_terrain(heightmap, params):
    """Crea la malla del terreno, la suaviza con subdivisión y le asigna material."""
    padded = pad_and_taper(heightmap, params.margin_cols, params.margin_rows)
    vertices, faces = build_grid(padded, params.cell_x, params.cell_y,
                                 params.height_scale, params.margin_cols,
                                 params.margin_rows)
    mesh = bpy.data.meshes.new("TerrenoMesh")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True

    terrain = bpy.data.objects.new("Terreno", mesh)
    bpy.context.scene.collection.objects.link(terrain)

    subsurf = terrain.modifiers.new("Subdivision", "SUBSURF")
    subsurf.levels = params.subdiv_viewport
    subsurf.render_levels = params.subdiv_render
    terrain.data.materials.append(create_height_material(params))
    return terrain


def create_height_material(params):
    """Material cuyo color depende de la altura (coordenada Z del objeto).

    Nodos: Coordenadas de textura (Object) -> Separar XYZ -> Map Range
    -> Color Ramp -> Base Color del Principled BSDF.
    """
    mat = bpy.data.materials.new("MaterialAltura")
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()

    coords = nodes.new("ShaderNodeTexCoord")
    separate = nodes.new("ShaderNodeSeparateXYZ")
    map_range = nodes.new("ShaderNodeMapRange")
    map_range.inputs["From Min"].default_value = 0.0
    map_range.inputs["From Max"].default_value = params.height_scale
    ramp = nodes.new("ShaderNodeValToRGB")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    output = nodes.new("ShaderNodeOutputMaterial")

    stops = [  # (posición 0..1, color RGBA)
        (0.00, (0.02, 0.10, 0.30, 1)),   # agua profunda
        (0.10, (0.05, 0.35, 0.55, 1)),   # agua poco profunda
        (0.14, (0.80, 0.72, 0.48, 1)),   # arena
        (0.22, (0.12, 0.42, 0.14, 1)),   # vegetación
        (0.42, (0.30, 0.22, 0.12, 1)),   # tierra / roca café
        (0.60, (0.45, 0.43, 0.42, 1)),   # roca gris
        (0.78, (0.95, 0.96, 1.00, 1)),   # nieve
    ]
    ramp.color_ramp.elements[0].position = stops[0][0]
    ramp.color_ramp.elements[0].color = stops[0][1]
    ramp.color_ramp.elements[1].position = stops[-1][0]
    ramp.color_ramp.elements[1].color = stops[-1][1]
    for pos, color in stops[1:-1]:
        element = ramp.color_ramp.elements.new(pos)
        element.color = color

    bsdf.inputs["Roughness"].default_value = 0.7
    links.new(coords.outputs["Object"], separate.inputs["Vector"])
    links.new(separate.outputs["Z"], map_range.inputs["Value"])
    links.new(map_range.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return mat


def create_ocean(params, length_x):
    """Plano grande de agua a la altura water_level: rellena los valles y oculta el borde."""
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(length_x / 2.0, 0, 0))
    ocean = bpy.context.active_object
    ocean.name = "Oceano"
    ocean.scale = (length_x * 3.0, 600.0, 1.0)
    ocean.location.z = params.water_level * params.height_scale
    mat = bpy.data.materials.new("MaterialAgua")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.02, 0.12, 0.28, 1)
    bsdf.inputs["Roughness"].default_value = 0.22
    ocean.data.materials.append(mat)
    return ocean


# ------------------------------------------------------- mundo e iluminación
def setup_world():
    """Fondo tipo escenario: degradado vertical según la dirección del rayo.

    Cerca del horizonte el cielo es naranja, sube a morado y termina en azul noche.
    """
    world = bpy.data.worlds.new("Fondo")
    bpy.context.scene.world = world
    nodes, links = world.node_tree.nodes, world.node_tree.links
    nodes.clear()
    coords = nodes.new("ShaderNodeTexCoord")
    separate = nodes.new("ShaderNodeSeparateXYZ")
    map_range = nodes.new("ShaderNodeMapRange")
    map_range.inputs["From Min"].default_value = -0.05   # z de la dirección: 0 = horizonte
    map_range.inputs["From Max"].default_value = 0.75
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (1.0, 0.45, 0.25, 1)    # horizonte cálido
    mid = ramp.color_ramp.elements.new(0.25)
    mid.color = (0.35, 0.08, 0.40, 1)                           # morado
    ramp.color_ramp.elements[1].position = 0.8
    ramp.color_ramp.elements[1].color = (0.01, 0.02, 0.12, 1)   # azul noche
    background = nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = 1.0
    output = nodes.new("ShaderNodeOutputWorld")
    links.new(coords.outputs["Generated"], separate.inputs["Vector"])
    links.new(separate.outputs["Z"], map_range.inputs["Value"])
    links.new(map_range.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])


def create_area_light(name, color, energy, size, location, parent):
    """Crea una luz de área apuntando al `parent` (así la luz viaja con el vuelo)."""
    data = bpy.data.lights.new(name, "AREA")
    data.color = color
    data.energy = energy
    data.size = size
    light = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(light)
    light.parent = parent
    light.location = location
    look_at_constraint(light, parent)
    return light


def setup_three_point_lighting(playhead, params):
    """Iluminación de tres puntos relativa al punto que recorre la canción."""
    create_area_light("LuzClave", params.key_color, params.key_energy, 14,
                      (-10, -16, 18), playhead)
    create_area_light("LuzRelleno", params.fill_color, params.fill_energy, 20,
                      (-14, 18, 10), playhead)
    create_area_light("LuzContorno", params.rim_color, params.rim_energy, 10,
                      (22, 2, 12), playhead)


# --------------------------------------------------------------------- cámara
def camera_waypoints(length_x):
    """Puntos de paso (x, y, z) de la cámara: un vuelo ondulado de principio a fin.

    La cámara va unos 32 m detrás del cabezal para ver el terreno "venir".
    """
    back = 32.0
    return [
        (-back, -24.0, 15.0),
        (length_x * 0.25 - back, -14.0, 11.0),
        (length_x * 0.50 - back, 16.0, 17.0),
        (length_x * 0.75 - back, -12.0, 11.0),
        (length_x - back, 20.0, 15.0),
    ]


def create_camera_path(waypoints):
    """Crea la curva Bézier por la que viaja la cámara (handles calculados en bezier.py)."""
    curve = bpy.data.curves.new("TrayectoriaCamara", "CURVE")
    curve.dimensions = "3D"
    curve.use_path = True
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(len(waypoints) - 1)
    handles = handles_from_waypoints(waypoints)
    for point, position, (left, right) in zip(spline.bezier_points, waypoints, handles):
        point.co = position
        point.handle_left_type = point.handle_right_type = "FREE"
        point.handle_left = left
        point.handle_right = right
    path = bpy.data.objects.new("TrayectoriaCamara", curve)
    bpy.context.scene.collection.objects.link(path)
    return path


def create_playhead(length_x, total_frames):
    """Empty que avanza a velocidad constante sobre el eje de tiempo de la canción.

    Es el punto que mira la cámara y el padre de las luces: garantiza que lo
    que se ve en pantalla coincide con el instante de audio que suena.
    """
    playhead = bpy.data.objects.new("Cabezal", None)
    playhead.empty_display_type = "PLAIN_AXES"
    bpy.context.scene.collection.objects.link(playhead)
    playhead.location = (0, 0, 2)
    playhead.keyframe_insert("location", frame=1)
    playhead.location = (length_x, 0, 2)
    playhead.keyframe_insert("location", frame=total_frames)
    set_linear_interpolation(playhead)
    return playhead


def set_linear_interpolation(obj):
    """Fuerza interpolación lineal en todos los keyframes (velocidad constante)."""
    for fcurve in obj.animation_data.action.layers[0].strips[0].channelbags[0].fcurves \
            if hasattr(obj.animation_data.action, "layers") else obj.animation_data.action.fcurves:
        for keyframe in fcurve.keyframe_points:
            keyframe.interpolation = "LINEAR"


def create_camera(path, playhead, total_frames, params):
    """Cámara que sigue la curva Bézier (Follow Path) y mira al cabezal (Track To)."""
    data = bpy.data.cameras.new("Camara")
    data.lens = params.camera_lens_mm
    data.clip_end = 1000.0
    camera = bpy.data.objects.new("Camara", data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera

    follow = camera.constraints.new("FOLLOW_PATH")
    follow.target = path
    follow.use_fixed_location = True
    follow.offset_factor = 0.0
    follow.keyframe_insert("offset_factor", frame=1)
    follow.offset_factor = 1.0
    follow.keyframe_insert("offset_factor", frame=total_frames)
    look_at_constraint(camera, playhead)
    set_linear_interpolation(camera)
    return camera


# --------------------------------------------------------------------- render
def pick_engine(requested):
    """Regresa el nombre del motor disponible en esta versión de Blender."""
    available = {item.identifier for item in
                 bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    if requested == "CYCLES":
        return "CYCLES"
    for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        if name in available:
            return name
    return "CYCLES"


def configure_render(args, total_frames):
    scene = bpy.context.scene
    scene.render.engine = pick_engine(args.engine)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.frame_start, scene.frame_end = 1, total_frames
    scene.render.image_settings.file_format = "PNG"
    if scene.render.engine == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 4
    try:
        scene.view_settings.view_transform = "AgX"
    except TypeError:
        pass


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heightmap", required=True)
    parser.add_argument("--out", default="output")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--engine", choices=["CYCLES", "EEVEE"], default="EEVEE")
    parser.add_argument("--height-scale", type=float, default=None)
    parser.add_argument("--frames", default="", help="lista separada por comas; vacío = todos")
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--save-blend", action="store_true")
    args = parser.parse_args(argv)

    params = SceneParams()
    if args.height_scale:
        params.height_scale = args.height_scale
    heightmap = np.load(args.heightmap)
    meta_path = os.path.splitext(args.heightmap)[0] + ".json"
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    total_frames = int(round(meta["duration_s"] * args.fps))
    seconds_per_col = meta["duration_s"] / meta["cols"]
    length_x = meta["cols"] * params.cell_x       # X avanza 1 columna por cada seconds_per_col

    clear_scene()
    create_terrain(heightmap, params)
    create_ocean(params, length_x)
    setup_world()
    playhead = create_playhead(length_x, total_frames)
    setup_three_point_lighting(playhead, params)
    path = create_camera_path(camera_waypoints(length_x))
    create_camera(path, playhead, total_frames, params)
    configure_render(args, total_frames)

    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(
            os.path.join(args.out, "paisaje.blend")))

    scene = bpy.context.scene
    if args.frames:
        frame_list = [int(f) for f in args.frames.split(",")]
    else:
        frame_list = list(range(1, total_frames + 1, args.frame_step))
    for frame in frame_list:
        scene.frame_set(frame)
        scene.render.filepath = os.path.abspath(
            os.path.join(args.out, "frames", f"frame_{frame:04d}.png"))
        bpy.ops.render.render(write_still=True)
        print(f"Cuadro {frame}/{total_frames} listo", flush=True)
    print(f"Duración por columna: {seconds_per_col:.3f} s")


if __name__ == "__main__":
    main()
