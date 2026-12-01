"""Pipeline completo: audio -> heightmap -> escena Blender -> cuadros -> video MP4.

Ejemplo:
    python src/run_pipeline.py --audio assets/demo_track.wav --out output
"""
import argparse
import os
import subprocess
import sys

import numpy as np

import audio_analysis
from config import AudioParams

HERE = os.path.dirname(os.path.abspath(__file__))


def run_analysis(audio_path, out_dir, params):
    heightmap, meta = audio_analysis.build_heightmap(audio_path, params)
    npy_path, _ = audio_analysis.save_heightmap(heightmap, meta, out_dir)
    print(f"Heightmap {heightmap.shape[0]}x{heightmap.shape[1]} guardado en {npy_path}")
    return npy_path, meta


def run_blender(args, heightmap_path):
    """Ejecuta blender_scene.py con Blender (si se indica --blender) o con el módulo bpy."""
    scene_args = ["--heightmap", heightmap_path, "--out", args.out,
                  "--fps", str(args.fps), "--width", str(args.width),
                  "--height", str(args.height), "--samples", str(args.samples),
                  "--engine", args.engine, "--frame-step", str(args.frame_step),
                  "--save-blend"]
    script = os.path.join(HERE, "blender_scene.py")
    if args.blender:
        command = [args.blender, "--background", "--python", script, "--"] + scene_args
    else:
        command = [sys.executable, script] + scene_args
    subprocess.run(command, check=True)


def make_video(args, audio_path, duration_s):
    """Une los cuadros PNG con el audio usando FFmpeg."""
    frames = os.path.join(args.out, "frames")
    output = os.path.join(args.out, "paisaje.mp4")
    sequence_fps = args.fps / args.frame_step
    names = sorted(n for n in os.listdir(frames) if n.startswith("frame_"))
    for i, name in enumerate(names):   # FFmpeg necesita numeración consecutiva
        os.replace(os.path.join(frames, name), os.path.join(frames, f"seq_{i:05d}.png"))
    command = ["ffmpeg", "-y", "-framerate", str(sequence_fps),
               "-i", os.path.join(frames, "seq_%05d.png"), "-i", audio_path,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-t", f"{duration_s:.3f}", output]
    subprocess.run(command, check=True)
    print(f"Video listo: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, help="pista en formato WAV")
    parser.add_argument("--out", default="output")
    parser.add_argument("--blender", default="", help="ruta al ejecutable de Blender")
    parser.add_argument("--engine", choices=["CYCLES", "EEVEE"], default="EEVEE")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--frame-step", type=int, default=1,
                        help="renderiza 1 de cada N cuadros (vista previa rápida)")
    parser.add_argument("--only-analysis", action="store_true")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--height-scale", type=float, default=None)
    args = parser.parse_args()

    heightmap_path, meta = run_analysis(args.audio, args.out, AudioParams())
    if args.only_analysis:
        return
    run_blender(args, heightmap_path)
    if not args.skip_video:
        make_video(args, args.audio, meta["duration_s"])


if __name__ == "__main__":
    main()
