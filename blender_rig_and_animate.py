"""
Create shared humanoid rigs and Idle/Walk/Run/Crouch animation clips for
all GLB characters. Requires Blender 3.6+.

Run from the game project root:
  blender --background --python blender_rig_and_animate.py

The script reads ./models/*.glb and writes ./models/rigged/<same filename>.
The game automatically prefers models/rigged versions when present.

NOTE: The supplied prototype characters consist of separate rigid mesh pieces.
This script binds each piece to its nearest bone (rigid weights). It creates
real armatures and animation clips, but smooth joint deformation still requires
retopology and manual skin-weight painting in Blender.
"""
import bpy
import math
from pathlib import Path
from mathutils import Vector

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "models"
OUTPUT_DIR = INPUT_DIR / "rigged"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.armatures, bpy.data.actions):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)

def bounds_of(objects):
    pts = []
    for obj in objects:
        for corner in obj.bound_box:
            pts.append(obj.matrix_world @ Vector(corner))
    return (
        Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
        Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    )

def add_bone(eb, name, head, tail, parent=None, connected=False):
    b = eb.new(name)
    b.head, b.tail = head, tail
    if parent:
        b.parent = eb[parent]
        b.use_connect = connected
    return b

def build_armature(name, lo, hi):
    c = (lo + hi) * .5
    h, w = hi.z - lo.z, hi.x - lo.x
    x, y, z0 = c.x, c.y, lo.z
    z = lambda f: z0 + h*f
    sx, ex, wx, hx = max(w*.18,.09), max(w*.34,.16), max(w*.39,.19), max(w*.16,.08)
    data = bpy.data.armatures.new(name + "_Humanoid")
    arm = bpy.data.objects.new(name + "_Armature", data)
    bpy.context.collection.objects.link(arm)
    arm.show_in_front = True
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = data.edit_bones

    add_bone(eb, "root", (x,y,z(.04)), (x,y,z(.12)))
    add_bone(eb, "pelvis", (x,y,z(.43)), (x,y,z(.53)), "root")
    add_bone(eb, "spine", (x,y,z(.53)), (x,y,z(.66)), "pelvis", True)
    add_bone(eb, "chest", (x,y,z(.66)), (x,y,z(.77)), "spine", True)
    add_bone(eb, "neck", (x,y,z(.77)), (x,y,z(.86)), "chest", True)
    add_bone(eb, "head", (x,y,z(.86)), (x,y,z(.99)), "neck", True)

    for side, sign in (("L",1),("R",-1)):
        sh, el, wr = (x+sign*sx,y,z(.75)), (x+sign*ex,y,z(.65)), (x+sign*wx,y,z(.55))
        hand = (x+sign*(wx+w*.045),y,z(.52))
        add_bone(eb, "upper_arm."+side, sh, el, "chest")
        add_bone(eb, "forearm."+side, el, wr, "upper_arm."+side, True)
        add_bone(eb, "hand."+side, wr, hand, "forearm."+side, True)
        hip = (x+sign*hx,y,z(.45))
        knee = (x+sign*hx*1.08,y,z(.25))
        ankle = (x+sign*hx*1.08,y,z(.075))
        toe = (x+sign*hx*1.08,y+max(hi.y-lo.y,.1)*.24,z(.035))
        add_bone(eb, "thigh."+side, hip, knee, "pelvis")
        add_bone(eb, "shin."+side, knee, ankle, "thigh."+side, True)
        add_bone(eb, "foot."+side, ankle, toe, "shin."+side, True)

    bpy.ops.object.mode_set(mode='OBJECT')
    arm.select_set(False)
    return arm

def segment_distance(p, a, b):
    ab = b-a
    den = ab.length_squared
    if den < 1e-10:
        return (p-a).length
    t = max(0.0, min(1.0, (p-a).dot(ab)/den))
    return (p-(a+t*ab)).length

def bind_rigid_pieces(meshes, arm):
    bones = list(arm.data.bones)
    for obj in meshes:
        center = obj.matrix_world @ (sum((Vector(v) for v in obj.bound_box), Vector()) / 8.0)
        nearest = min(bones, key=lambda b: segment_distance(center, b.head_local, b.tail_local))
        vg = obj.vertex_groups.get(nearest.name) or obj.vertex_groups.new(name=nearest.name)
        if obj.data.vertices:
            vg.add([v.index for v in obj.data.vertices], 1.0, 'REPLACE')
        mod = obj.modifiers.new("HumanoidArmature", 'ARMATURE')
        mod.object = arm
        obj.parent = arm
        obj.matrix_parent_inverse = arm.matrix_world.inverted()

def add_clip(arm, name, frames, pose_fn):
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    arm.animation_data_create()
    action = bpy.data.actions.new(name=name)
    arm.animation_data.action = action
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        for pb in arm.pose.bones:
            pb.rotation_mode = 'XYZ'
            pb.rotation_euler = (0,0,0)
        pose_fn(arm.pose.bones, frame)
        for pb in arm.pose.bones:
            pb.keyframe_insert(data_path="rotation_euler", frame=frame, group=pb.name)
    track = arm.animation_data.nla_tracks.new()
    track.name = name
    strip = track.strips.new(name, int(frames[0]), action)
    strip.name = name
    arm.animation_data.action = None
    arm.select_set(False)

def make_animations(arm):
    def idle(pb, f):
        q = math.sin((f-1)/47*math.tau)
        pb["head"].rotation_euler[1] = .025*q
        pb["chest"].rotation_euler[1] = .012*q
    def cycle(pb, f, amp):
        phase = (f-1)/24*math.tau
        s, c = math.sin(phase), math.cos(phase)
        pb["upper_arm.L"].rotation_euler[0] = .36*amp*s
        pb["upper_arm.R"].rotation_euler[0] = -.36*amp*s
        pb["forearm.L"].rotation_euler[0] = -.10*amp*max(0,s)
        pb["forearm.R"].rotation_euler[0] = -.10*amp*max(0,-s)
        pb["thigh.L"].rotation_euler[0] = -.42*amp*s
        pb["thigh.R"].rotation_euler[0] = .42*amp*s
        pb["shin.L"].rotation_euler[0] = .18*amp*max(0,c)
        pb["shin.R"].rotation_euler[0] = .18*amp*max(0,-c)
        pb["chest"].rotation_euler[1] = .025*amp*c
    def walk(pb, f): cycle(pb, f, 1.0)
    def run(pb, f): cycle(pb, f, 1.65)
    def crouch(pb, f):
        pb["spine"].rotation_euler[0] = -.16
        pb["chest"].rotation_euler[0] = -.12
        pb["thigh.L"].rotation_euler[0] = -.48
        pb["thigh.R"].rotation_euler[0] = -.48
        pb["shin.L"].rotation_euler[0] = .82
        pb["shin.R"].rotation_euler[0] = .82
        pb["upper_arm.L"].rotation_euler[0] = -.18
        pb["upper_arm.R"].rotation_euler[0] = -.18

    add_clip(arm, "Idle", [1,24,48], idle)
    add_clip(arm, "Walk", [1,7,13,19,25], walk)
    add_clip(arm, "Run", [1,5,9,13,17,21,25], run)
    add_clip(arm, "Crouch", [1,24], crouch)

def rig_one(source):
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(source))
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not meshes:
        raise RuntimeError("No mesh objects in " + source.name)
    lo, hi = bounds_of(meshes)
    arm = build_armature(source.stem, lo, hi)
    bind_rigid_pieces(meshes, arm)
    make_animations(arm)

    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.context.scene.objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = arm
    target = OUTPUT_DIR / source.name
    bpy.ops.export_scene.gltf(
        filepath=str(target),
        export_format='GLB',
        export_skins=True,
        export_animations=True,
        export_nla_strips=True,
        export_force_sampling=True,
        export_apply=False
    )
    print("Exported rigged animated GLB:", target)

def main():
    sources = sorted(p for p in INPUT_DIR.glob("*.glb") if p.parent == INPUT_DIR)
    for src in sources:
        try:
            rig_one(src)
        except Exception as exc:
            print("FAILED", src.name, repr(exc))
    print("Done. Animated rigged GLBs are in", OUTPUT_DIR)

if __name__ == "__main__":
    main()
