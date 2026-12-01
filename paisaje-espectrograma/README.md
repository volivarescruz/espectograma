# Paisaje 3D generado a partir del espectrograma de una pista musical

Proyecto final de **Graficación por Computadora** — Escuela Superior de Cómputo (IPN),
Ingeniería en Sistemas Computacionales, grupo 6CV3.

**Integrante:** Víctor Manuel Olivares Cruz

## Descripción general

El programa toma una pista de audio en formato WAV, calcula su espectrograma con la
Transformada Rápida de Fourier (FFT) y lo convierte en un mapa de alturas (*heightmap*).
Con ese mapa se construye en Blender un terreno 3D: donde la canción suena fuerte
(por ejemplo un bombo) el terreno se eleva y donde hay silencio se hunde. La escena se
completa con un material que cambia de color según la altura, iluminación de tres puntos
y una cámara que recorre el paisaje sobre una curva Bézier. El resultado es un video
con el audio original.

![Cuadro del resultado](docs/figures/fig_cuadro_final.png)

## Tecnologías utilizadas

| Herramienta | Uso |
|---|---|
| Python 3 | Lenguaje principal |
| NumPy / SciPy | STFT con FFT, lectura de WAV, suavizado |
| Blender (API `bpy`) | Malla, material, luces, cámara y render |
| FFmpeg | Unir cuadros PNG y audio en un MP4 |
| pytest | Pruebas automáticas |

## Estructura del repositorio

```
src/
  config.py          parámetros configurables (audio y escena)
  audio_analysis.py  WAV -> STFT -> bandas -> dB -> heightmap
  terrain.py         heightmap -> vértices y caras (sin depender de Blender)
  bezier.py          De Casteljau y cálculo de handles de la trayectoria
  blender_scene.py   escena completa en Blender (malla, material, luces, cámara, render)
  run_pipeline.py    ejecuta todo el proceso
  demo_audio.py      genera una pista de prueba de 40 s
tests/               pruebas unitarias y de integración
tools/               scripts que generan las figuras del documento
assets/demo_track.wav  pista de prueba (generada por código)
docs/                figuras y documento técnico
```

## Instalación

1. Instalar Python 3.10 o superior y FFmpeg (debe estar en el PATH).
2. Instalar Blender (probado con la API `bpy` 5.3.0). Alternativa: `pip install bpy`.
3. Instalar dependencias:

```bash
pip install numpy scipy pytest
```

## Ejecución

Generar la pista de prueba (opcional, ya viene en `assets/`):

```bash
python src/demo_audio.py --out assets/demo_track.wav
```

Con tu propia pista (`mi_cancion.wav`) y Blender instalado:

```bash
python src/run_pipeline.py --audio mi_cancion.wav --out output \
       --blender "C:/Program Files/Blender Foundation/Blender 4.2/blender.exe" \
       --engine EEVEE --width 1920 --height 1080
```

Con el módulo `bpy` instalado con pip, se omite `--blender`.

Opciones útiles:

* `--engine CYCLES --samples 64` : render con trazado de rayos (CPU).
* `--frame-step 4` : vista previa rápida (1 de cada 4 cuadros).
* `--only-analysis` : solo calcula y guarda el heightmap.
* `--height-scale 12` : altura máxima del terreno.

Los parámetros del análisis (bandas, resolución, contraste) y de la escena (luces,
colores, lente) están en `src/config.py`.

## Pruebas

```bash
python -m pytest tests
```

## Evidencias visuales

| Heightmap | Malla con subdivisión |
|---|---|
| ![heightmap](docs/figures/fig_heightmap.png) | ![malla](docs/figures/fig_malla_con_subdivision.png) |

## Uso de herramientas de IA

Este proyecto se desarrolló con apoyo de un asistente de IA (Claude, de Anthropic).
El detalle de qué se hizo con apoyo de IA y qué aportó el autor está en la sección
"Uso de Herramientas de IA" del documento técnico.
