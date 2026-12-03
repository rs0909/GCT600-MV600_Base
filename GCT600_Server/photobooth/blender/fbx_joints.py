"""Blender script: per-frame world positions of the key bones of a motion-capture FBX, written as JSON.

Run by photobooth/mocap_template.py (or by hand):
    blender -b --python photobooth/blender/fbx_joints.py -- <fbx> <out.json> [step] [first] [last]

The skeleton is the 2019 KCISA taekwondo poomsae mocap (HumanIK names, prefix "TaekwondoCharacter_"); any FBX whose
bone names end with the names below works. Blender world: Z up, metres.
Output: {"fbx", "fps", "frames": [{"frame", "<bone>": [[head xyz], [tail xyz]], "head_axes": [x, y, z columns]}]}
"""
import json
import sys

import bpy

BONES = ["Hips", "Spine", "Spine2", "Neck", "Head",
         "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandMiddle1",
         "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandMiddle1",
         "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftFootMiddle1",
         "RightUpLeg", "RightLeg", "RightFoot", "RightFootMiddle1"]

args = sys.argv[sys.argv.index("--") + 1:]
path, out = args[0], args[1]
step = int(args[2]) if len(args) > 2 else 1
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=path, automatic_bone_orientation=False)
scene = bpy.context.scene
arm = next(o for o in scene.objects if o.type == "ARMATURE")
action = arm.animation_data.action
first = int(args[3]) if len(args) > 3 else int(action.frame_range[0])
last = int(args[4]) if len(args) > 4 else int(action.frame_range[1])


def bone(name):
    for pb in arm.pose.bones:
        if pb.name == name or pb.name.endswith("_" + name) or pb.name.endswith(":" + name):
            return pb
    raise KeyError(f"No bone named like '{name}' in {path}")


pose_bones = {b: bone(b) for b in BONES}
frames = []
for f in range(first, last + 1, step):
    scene.frame_set(f)
    mw = arm.matrix_world
    row = {"frame": f}
    for b, pb in pose_bones.items():
        row[b] = [list(mw @ pb.head), list(mw @ pb.tail)]
    hm = (mw @ pose_bones["Head"].matrix).to_3x3()
    row["head_axes"] = [list(hm.col[0]), list(hm.col[1]), list(hm.col[2])]
    frames.append(row)
with open(out, "w") as fh:
    json.dump({"fbx": path, "fps": scene.render.fps / scene.render.fps_base / step, "frames": frames}, fh)
print(f"EXPORTED {len(frames)} frames -> {out}")
