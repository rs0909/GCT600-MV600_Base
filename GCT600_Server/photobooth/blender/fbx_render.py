"""Blender script: render one frame of a motion-capture FBX character from a given camera spot (reference photo
for a booth template, photobooth/mocap_template.py).

    blender -b --python photobooth/blender/fbx_render.py -- <fbx> <frame> <cam x,y,z> <target x,y,z> <out.png> [w h]

Workbench engine, light grey background. Unskinned hair meshes (left floating by the FBX export) are hidden.
"""
import os
import sys

import bpy
import mathutils

args = sys.argv[sys.argv.index("--") + 1:]
path, frame = args[0], int(args[1])
cam_pos = mathutils.Vector([float(v) for v in args[2].split(",")])
target = mathutils.Vector([float(v) for v in args[3].split(",")])
out = args[4]
w, h = (int(args[5]), int(args[6])) if len(args) > 6 else (480, 640)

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
scene.frame_set(frame)
cam.location = cam_pos
cam.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = os.path.abspath(out)
bpy.ops.render.render(write_still=True)
print(f"RENDERED frame {frame} -> {out}")
