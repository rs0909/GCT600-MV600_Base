"""Blender script: render a list of frames of a motion-capture FBX character from a fixed camera spot and encode
them as an H.264 MP4 (the booth's demonstration clip of a target move, photobooth/mocap_template.py).

    blender -b --python photobooth/blender/fbx_clip.py -- <fbx> <frames.json> <cam x,y,z> <target x,y,z> <out.mp4>
                                                          [w h fps flip]

frames.json: a JSON list of FBX frame numbers in playback order (repeats hold a pose). flip=1 mirrors the picture.
Workbench engine, light grey background; unskinned hair meshes (left floating by the FBX export) are hidden.
"""
import json
import os
import sys
import tempfile

import bpy
import mathutils

args = sys.argv[sys.argv.index("--") + 1:]
path, frames_file = args[0], args[1]
cam_pos = mathutils.Vector([float(v) for v in args[2].split(",")])
target = mathutils.Vector([float(v) for v in args[3].split(",")])
out = os.path.abspath(args[4])
w, h = (int(args[5]), int(args[6])) if len(args) > 6 else (480, 640)
fps = int(args[7]) if len(args) > 7 else 30
flip = len(args) > 8 and args[8] == "1"
frames = json.load(open(frames_file))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=path, automatic_bone_orientation=False)
scene = bpy.context.scene
for o in list(scene.objects):
    if o.type == "LIGHT":
        bpy.data.objects.remove(o)
    elif o.type == "MESH" and "hair" in o.name.lower() and not any(m.type == "ARMATURE" for m in o.modifiers):
        o.hide_render = True
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "MATERIAL"
scene.render.resolution_x, scene.render.resolution_y = w, h
world = bpy.data.worlds.new("Background")
world.color = (0.82, 0.82, 0.82)
scene.world = world
cam_data = bpy.data.cameras.new("Camera")
cam_data.lens = 40
cam = bpy.data.objects.new("Camera", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam.location = cam_pos
cam.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()

# 1. Each distinct frame once, as PNG.
tmp = tempfile.mkdtemp(prefix="booth_clip_")
rendered = {}
for f in sorted(set(frames)):
    scene.frame_set(f)
    scene.render.filepath = os.path.join(tmp, f"f{f:06d}.png")
    bpy.ops.render.render(write_still=True)
    rendered[f] = scene.render.filepath

# 2. The list (with repeats) through the sequencer into an MP4.
enc = bpy.data.scenes.new("Encode")
enc.render.resolution_x, enc.render.resolution_y = w, h
enc.render.resolution_percentage = 100
enc.render.fps = fps
enc.render.use_sequencer = True
seq = enc.sequence_editor_create()
first = rendered[frames[0]]
strip = seq.sequences.new_image("clip", first, channel=1, frame_start=1)
for f in frames[1:]:
    strip.elements.append(os.path.basename(rendered[f]))
strip.directory = tmp + os.sep
strip.use_flip_x = flip
enc.frame_start, enc.frame_end = 1, len(frames)
enc.render.image_settings.file_format = "FFMPEG"
enc.render.ffmpeg.format = "MPEG4"
enc.render.ffmpeg.codec = "H264"
enc.render.ffmpeg.constant_rate_factor = "HIGH"
enc.render.ffmpeg.gopsize = fps
enc.render.ffmpeg.audio_codec = "NONE"
enc.render.filepath = out
bpy.ops.render.render(animation=True, scene=enc.name)
# Blender appends the frame range to movie names unless the path already ends with an extension it accepts.
if not os.path.exists(out):
    folder = os.path.dirname(out)
    stem = os.path.splitext(os.path.basename(out))[0]
    made = [p for p in os.listdir(folder) if p.startswith(stem) and p.endswith(".mp4")]
    if made:
        os.replace(os.path.join(folder, made[0]), out)
print(f"RENDERED {len(frames)} frames ({len(rendered)} distinct) -> {out}")
