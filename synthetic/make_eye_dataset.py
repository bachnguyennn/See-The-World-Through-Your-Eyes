"""Render a synthetic EyeNeRF dataset (eye images + masks + ground-truth scene views) in Blender.

The eye is built to the exact cornea model EyeNeRF assumes (eyenerf_datamanager.py:
ellipsoid cap, apex radius of curvature R = 7.8 mm, eccentricity 0.5, height 2.18 mm,
so limbus radius 5.5186 mm). A static camera photographs the eye while it moves and
rotates a little between frames, like the real captures (static camera, moving person).

Outputs (in --out):
    images/frame_XXX.tif      16-bit eye renders (training images)
    masks/frame_XXX.png       limbus (iris boundary) mask, 8-bit single channel
    gt/view_XXX.png           ground truth: the scene seen from the eye, eye hidden
    transforms_train.json     EyeNeRF format, read directly by `ns-train cornea`
    transforms_test.json      GT cameras in the same (NeRF) frame -> eval split
    gt_locs.pkl               true cornea apex per frame, for --pipeline.datamanager.hardcoded-xyz
    scene_info.json           all parameters + sanity checks

Run (Blender 4.2+ / 5.x, Cycles):
    blender -b                    -P synthetic/make_eye_dataset.py -- --demo-scene --out data/synth_demo
    blender -b classroom.blend    -P synthetic/make_eye_dataset.py -- --out data/synth_classroom \
        --eye-pos 1.0 -2.0 1.2 --look-at 1.0 2.0 1.1

Coordinate frames: Blender cameras and nerfstudio both use -Z forward, +Y up, so a Blender
matrix_world is a valid nerfstudio camera-to-world. EyeNeRF puts every training camera at a
fixed pose F (`fake_tform` in gen_masks_offline.py) and works in metres, so every other camera
is exported as F @ inv(C_train) @ C (the authors' synthetic path does the same, assuming the
training camera already has rotation F).
"""

import argparse
import json
import math
import pickle
import struct
import sys
import zlib
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

# --- EyeNeRF's cornea model (eyenerf_datamanager.py), metres ----------------------------
R_APEX = 0.0078
ECC = 0.5
P = 1.0 - ECC**2
T_MAX = 0.00218
R_LIMBUS = math.sqrt(2 * R_APEX * T_MAX - P * T_MAX**2)  # 5.5186 mm, the code's constant
EYEBALL_R = 0.012
Z_LIMBUS = math.sqrt(EYEBALL_R**2 - R_LIMBUS**2)  # limbus plane, from eyeball centre
Z_APEX = Z_LIMBUS + T_MAX
CORNEA_IOR = 1.376
AQUEOUS_IOR = 1.336

F_TRAIN = Matrix(((-1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True,
                   help="Output folder. If it already has files, a new one is made next to it (<out>_2, <out>_3, ...).")
    p.add_argument("--overwrite", action="store_true", help="Write into --out even if it already has files.")
    p.add_argument("--demo-scene", action="store_true", help="Build a simple coloured room instead of using the open .blend.")
    p.add_argument("--eye-pos", type=float, nargs=3, default=[0.0, 0.0, 1.5], help="Eyeball centre (world, m).")
    p.add_argument("--look-at", type=float, nargs=3, default=[0.0, 2.0, 1.3],
                   help="Point the person looks at. The camera sits on the line eye->look-at.")
    p.add_argument("--cam-dist", type=float, default=0.5, help="Camera to eye distance (m).")
    p.add_argument("--lens", type=float, default=167.0, help="Focal length (mm, 36 mm sensor). EyeNeRF default.")
    p.add_argument("--res", type=int, nargs=2, default=[2000, 1334], help="Training image size.")
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--move", type=float, default=0.015, help="Max sideways/up-down eye offset per frame (m).")
    p.add_argument("--move-depth", type=float, default=0.02, help="Max offset towards/away from camera (m).")
    p.add_argument("--gaze-jitter", type=float, default=10.0, help="Max gaze yaw/pitch away from the camera (deg).")
    p.add_argument("--samples", type=int, default=2048, help="Cycles samples for eye renders.")
    p.add_argument("--denoise", action="store_true", help="Denoise eye renders (can smear faint reflections).")
    p.add_argument("--exposure", type=float, default=0.0, help="Exposure (stops) for eye renders.")
    p.add_argument("--cornea-metallic", type=float, default=0.0,
                   help="Metallic of the cornea's front surface. 1.0 = perfect mirror: much clearer reflections, "
                        "but the iris is hidden and the eye is no longer realistic (upper-bound experiment).")
    p.add_argument("--crop-margin", type=float, default=0.5,
                   help="Only render the eye's bounding box grown by this fraction (rest is black). <0 renders all.")
    p.add_argument("--gt-grid", type=int, nargs=2, default=[3, 3], help="GT views: yaw x pitch grid.")
    p.add_argument("--gt-spread", type=float, default=20.0, help="GT views span +-this many degrees.")
    p.add_argument("--gt-fov", type=float, default=70.0, help="GT horizontal field of view (deg).")
    p.add_argument("--gt-res", type=int, nargs=2, default=[512, 512])
    p.add_argument("--gt-samples", type=int, default=256)
    p.add_argument("--rig", default=None,
                   help="Name of an eye object in the .blend (e.g. the Gumroad eye rig) to use instead of the "
                        "procedural sclera+iris. It is parented to the eye root as-is: set it up so the eyeball "
                        "centre is at its origin, the gaze is local +Z, size 24 mm, and hide its own cornea.")
    p.add_argument("--iris-color", type=float, nargs=3, default=[0.09, 0.05, 0.025], help="Base iris colour (linear RGB).")
    p.add_argument("--pupil", type=float, default=0.35, help="Pupil radius as a fraction of the iris radius.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    return p.parse_args(argv)


# --- geometry -----------------------------------------------------------------------------
def revolve(name, profile, segments=256):
    """Surface of revolution around local Z. profile: [(r, z), ...]; r == 0 makes a pole."""
    verts, faces, rings = [], [], []
    for r, z in profile:
        if r < 1e-12:
            rings.append([len(verts)])
            verts.append((0.0, 0.0, z))
        else:
            ring = []
            for k in range(segments):
                a = 2 * math.pi * k / segments
                ring.append(len(verts))
                verts.append((r * math.cos(a), r * math.sin(a), z))
            rings.append(ring)
    for a_ring, b_ring in zip(rings, rings[1:]):
        for k in range(segments):
            k2 = (k + 1) % segments
            if len(a_ring) == 1:
                faces.append((a_ring[0], b_ring[k], b_ring[k2]))
            elif len(b_ring) == 1:
                faces.append((a_ring[k], b_ring[0], a_ring[k2]))
            else:
                faces.append((a_ring[k], b_ring[k], b_ring[k2], a_ring[k2]))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh


def orient(mesh, outward):
    """Flip faces so each normal agrees with outward(center) (a Vector)."""
    for poly in mesh.polygons:
        if poly.normal.dot(outward(poly.center)) < 0:
            poly.flip()
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def cornea_meshes():
    n = 96
    cap = [(math.sqrt(max(2 * R_APEX * s - P * s * s, 0.0)), Z_APEX - s)
           for s in (T_MAX * (i / n) ** 2 for i in range(n + 1))]  # denser near the apex
    front = revolve("cornea_front", cap)
    orient(front, lambda c: c - Vector((0, 0, Z_LIMBUS - 0.05)))
    back = revolve("cornea_back", [(R_LIMBUS, Z_LIMBUS), (0.0, Z_LIMBUS)])  # separate verts: sharp limbus edge
    orient(back, lambda c: Vector((0, 0, -1)))
    return front, back


def sclera_mesh():
    th_l = math.atan2(R_LIMBUS, Z_LIMBUS)
    n = 64
    prof = [(EYEBALL_R * math.sin(t), EYEBALL_R * math.cos(t))
            for t in (math.pi - (math.pi - th_l) * i / n for i in range(n + 1))]
    m = revolve("sclera", prof, 128)
    orient(m, lambda c: c)
    return m


def iris_mesh():
    z = Z_LIMBUS - 0.0004
    m = revolve("iris", [(0.0, z), (R_LIMBUS * 0.5, z), (R_LIMBUS * 0.999, z)], 128)
    orient(m, lambda c: Vector((0, 0, 1)))
    return m


# --- materials ----------------------------------------------------------------------------
def new_material(name):
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    return mat, nt, bsdf


def set_input(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return


def cornea_material(name="cornea", ior=CORNEA_IOR, metallic=0.0):
    mat, _, b = new_material(name)
    set_input(b, ["Base Color"], (1, 1, 1, 1))
    set_input(b, ["Metallic"], metallic)
    set_input(b, ["Roughness"], 0.0)
    set_input(b, ["IOR"], ior)
    set_input(b, ["Transmission Weight", "Transmission"], 1.0)
    return mat


def sclera_material():
    mat, _, b = new_material("sclera")
    set_input(b, ["Base Color"], (0.8, 0.76, 0.72, 1))
    set_input(b, ["Roughness"], 0.35)
    return mat


def iris_material(color, pupil):
    """Radial-fibre iris, black pupil, darker limbal ring. Coordinates from object space."""
    mat, nt, b = new_material("iris")
    N, L = nt.nodes, nt.links

    def node(t, **kw):
        n = N.new(t)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def math_node(op, a, bval=None):
        n = node("ShaderNodeMath", operation=op)
        L.new(a, n.inputs[0]) if not isinstance(a, (int, float)) else setattr(n.inputs[0], "default_value", a)
        if bval is not None:
            if isinstance(bval, (int, float)):
                n.inputs[1].default_value = bval
            else:
                L.new(bval, n.inputs[1])
        return n.outputs[0]

    tc = node("ShaderNodeTexCoord")
    sep = node("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sep.inputs[0])
    x, y = sep.outputs[0], sep.outputs[1]
    r = math_node("SQRT", math_node("ADD", math_node("MULTIPLY", x, x), math_node("MULTIPLY", y, y)))
    rn = math_node("DIVIDE", r, R_LIMBUS)
    ang = math_node("ARCTAN2", y, x)

    comb = node("ShaderNodeCombineXYZ")
    L.new(math_node("MULTIPLY", ang, 12.0), comb.inputs[0])   # many fibres around
    L.new(math_node("MULTIPLY", rn, 1.5), comb.inputs[1])     # stretched radially
    noise = node("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 8.0
    L.new(comb.outputs[0], noise.inputs["Vector"])
    ramp = node("ShaderNodeValToRGB")
    c = color
    ramp.color_ramp.elements[0].color = (c[0] * 0.25, c[1] * 0.25, c[2] * 0.25, 1)
    ramp.color_ramp.elements[1].color = (min(c[0] * 2.2, 1), min(c[1] * 2.2, 1), min(c[2] * 2.2, 1), 1)
    L.new(noise.outputs["Fac"], ramp.inputs["Fac"])

    not_pupil = math_node("GREATER_THAN", rn, pupil)
    limbal = math_node("SUBTRACT", 1.0, math_node("MULTIPLY", math_node("MAXIMUM", math_node("SUBTRACT", rn, 0.85), 0.0), 5.0))
    scale = math_node("MULTIPLY", not_pupil, limbal)
    vm = node("ShaderNodeVectorMath", operation="SCALE")
    L.new(ramp.outputs["Color"], vm.inputs[0])
    L.new(scale, vm.inputs["Scale"])
    L.new(vm.outputs[0], b.inputs["Base Color"])
    set_input(b, ["Roughness"], 0.6)
    return mat


# --- scene ----------------------------------------------------------------------------------
def link(obj, coll):
    coll.objects.link(obj)
    return obj


def mesh_object(name, mesh, mat, coll, parent=None):
    obj = bpy.data.objects.new(name, mesh)
    mesh.materials.append(mat)
    link(obj, coll)
    obj.parent = parent
    return obj


def remove_previous_run():
    """Delete the eye and cameras an earlier run left in this .blend (e.g. a scene saved after a run),
    so they don't show up twice in the reflections or GT views. The user's own scene is untouched."""
    old = bpy.data.collections.get("EyeNeRF_Eye")
    if old is not None:
        for o in list(old.all_objects):
            for child in o.children:  # e.g. a --rig parented to the old root: keep it, unparent it
                if child.name not in old.all_objects:
                    mw = child.matrix_world.copy()
                    child.parent = None
                    child.matrix_world = mw
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)
    for name in ("EyeNeRF_Cam", "EyeNeRF_GT"):
        o = bpy.data.objects.get(name)
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)
    for name in ("cornea", "cornea_back", "sclera", "iris"):  # stale materials, so the new ones keep their names
        m = bpy.data.materials.get(name)
        if m is not None and m.users == 0:
            bpy.data.materials.remove(m)


def fresh_out_dir(out, overwrite):
    """Return out, or out_2, out_3, ... if out already has files (never mixes two runs)."""
    out = out.resolve()
    if overwrite or not out.exists() or not any(out.iterdir()):
        return out
    k = 2
    while True:
        cand = out.with_name(f"{out.name}_{k}")
        if not cand.exists() or not any(cand.iterdir()):
            return cand
        k += 1


def build_eye(args, scene):
    coll = bpy.data.collections.new("EyeNeRF_Eye")
    scene.collection.children.link(coll)
    root = link(bpy.data.objects.new("EyeRoot", None), coll)
    root.empty_display_size = 0.015
    root.rotation_mode = "QUATERNION"
    front, back = cornea_meshes()
    cmat = cornea_material(metallic=args.cornea_metallic)
    # Behind the real cornea is aqueous humour (n = 1.336), nearly index-matched, so the inner surface
    # barely reflects. Glass-to-air here would make the flat back disk a second mirror and put a flipped
    # second copy of the scene in the eye, which EyeNeRF's single-reflection model can't explain.
    bmat = cornea_material("cornea_back", CORNEA_IOR / AQUEOUS_IOR)
    cornea_objs = [mesh_object("Cornea", front, cmat, coll, root), mesh_object("CorneaBack", back, bmat, coll, root)]
    extra = []
    if args.rig:
        rig = bpy.data.objects.get(args.rig)
        if rig is None:
            sys.exit(f"--rig: no object named {args.rig!r} in this .blend")
        rig.parent = root
        rig.matrix_parent_inverse = Matrix.Identity(4)
        extra = [rig] + list(rig.children_recursive)
    else:
        mesh_object("Sclera", sclera_mesh(), sclera_material(), coll, root)
        mesh_object("Iris", iris_mesh(), iris_material(args.iris_color, args.pupil), coll, root)
    return root, coll, cornea_objs, extra


def build_demo_scene(scene, eye, look):
    """Coloured room around the eye, with distinct objects on the side the eye looks at."""
    for o in list(scene.collection.all_objects):
        bpy.data.objects.remove(o, do_unlink=True)
    coll = bpy.data.collections.new("DemoRoom")
    scene.collection.children.link(coll)

    def mat(name, rgb, emit=0.0, checker=False):
        m, nt, b = new_material(name)
        set_input(b, ["Base Color"], (*rgb, 1))
        set_input(b, ["Roughness"], 0.5)
        if checker:
            ch = nt.nodes.new("ShaderNodeTexChecker")
            ch.inputs["Scale"].default_value = 8.0
            ch.inputs["Color1"].default_value = (*rgb, 1)
            ch.inputs["Color2"].default_value = (0.05, 0.05, 0.05, 1)
            nt.links.new(ch.outputs["Color"], b.inputs["Base Color"])
        if emit:
            set_input(b, ["Emission Color", "Emission"], (*rgb, 1))
            set_input(b, ["Emission Strength"], emit)
        return m

    def box(name, center, size, m):
        sx, sy, sz = (s / 2 for s in size)
        v = [(x, y, z) for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)]
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        me = bpy.data.meshes.new(name)
        me.from_pydata(v, [], f)
        me.materials.append(m)
        o = link(bpy.data.objects.new(name, me), coll)
        o.location = center
        return o

    def sphere(name, center, r, m):
        me = revolve(name, [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, 33)], 64)
        orient(me, lambda c: c)
        me.materials.append(m)
        o = link(bpy.data.objects.new(name, me), coll)
        o.location = center
        return o

    ex, ey, ez = eye
    d = (Vector(look) - Vector(eye)).normalized()
    # room 6 x 6 x 3 m centred on the eye, walls of different colours
    box("Floor", (ex, ey, -0.05), (6, 6, 0.1), mat("floor", (0.7, 0.7, 0.7), checker=True))
    box("Ceiling", (ex, ey, 3.05), (6, 6, 0.1), mat("ceiling", (0.9, 0.9, 0.9)))
    box("WallFront", (ex + d.x * 3, ey + d.y * 3, 1.5), (6 if abs(d.y) > abs(d.x) else 0.1, 0.1 if abs(d.y) > abs(d.x) else 6, 3),
        mat("wall_front", (0.15, 0.35, 0.8)))
    box("WallBack", (ex - d.x * 3, ey - d.y * 3, 1.5), (6 if abs(d.y) > abs(d.x) else 0.1, 0.1 if abs(d.y) > abs(d.x) else 6, 3),
        mat("wall_back", (0.85, 0.8, 0.6)))
    side = Vector((-d.y, d.x, 0)).normalized()
    for s, rgb, nm in ((1, (0.8, 0.25, 0.2), "WallLeft"), (-1, (0.25, 0.7, 0.3), "WallRight")):
        c = Vector((ex, ey, 1.5)) + side * 3 * s
        box(nm, c, (0.1 if abs(side.x) > abs(side.y) else 6, 6 if abs(side.x) > abs(side.y) else 0.1, 3), mat(nm, rgb))
    # objects in front of the eye (what the person "sees")
    base = Vector(eye) + d * 1.8
    box("RedCube", base + side * 0.6 + Vector((0, 0, -0.6)), (0.4, 0.4, 0.4), mat("red", (0.9, 0.1, 0.1)))
    sphere("YellowBall", base - side * 0.5 + Vector((0, 0, -0.4)), 0.25, mat("yellow", (0.95, 0.8, 0.1)))
    box("Table", base + Vector((0, 0, -0.85)), (1.8, 0.8, 0.05), mat("table", (0.45, 0.28, 0.15)))
    box("Lamp", base + Vector((0, 0, 1.2)), (0.6, 0.6, 0.05), mat("lamp", (1, 0.95, 0.85), emit=4.0))
    box("Poster", base + d * 1.15 + Vector((0, 0, 0.3)), (1.2 if abs(d.y) > abs(d.x) else 0.02, 0.02 if abs(d.y) > abs(d.x) else 1.2, 0.8),
        mat("poster", (0.9, 0.9, 0.9), checker=True))
    light = bpy.data.lights.new("Key", "AREA")
    light.energy = 150.0
    light.size = 1.5
    lo = link(bpy.data.objects.new("Key", light), coll)
    lo.location = (ex, ey, 2.9)
    world = bpy.data.worlds.new("DemoWorld")
    scene.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0.05, 0.05, 0.06, 1)


def setup_render(scene, args):
    scene.render.engine = "CYCLES"
    if args.device == "GPU":
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for dev_type in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
                try:
                    prefs.compute_device_type = dev_type
                    prefs.get_devices()
                    if any(d.type == dev_type for d in prefs.devices):
                        for d in prefs.devices:
                            d.use = True
                        scene.cycles.device = "GPU"
                        print(f"[eye] rendering on {dev_type}")
                        break
                except TypeError:
                    continue
        except Exception as e:
            print(f"[eye] GPU setup failed ({e}), using CPU")
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.film_transparent = False
    scene.cycles.max_bounces = 12
    scene.cycles.transmission_bounces = 12
    scene.cycles.glossy_bounces = 8


def set_output(scene, fmt, depth):
    s = scene.render.image_settings
    try:
        s.media_type = "IMAGE"
    except Exception:
        pass
    s.file_format = fmt
    s.color_mode = "RGB"
    s.color_depth = depth
    if fmt == "TIFF":
        s.tiff_codec = "DEFLATE"


def write_png_gray(path, arr):
    """8-bit single-channel PNG (nerfstudio masks must have one channel)."""
    h, w = arr.shape
    raw = b"".join(b"\x00" + arr[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def limbus_pixels(scene, cam, root):
    """Limbus circle projected into the image, pixel coords (x right, y down)."""
    pts = []
    for k in range(256):
        a = 2 * math.pi * k / 256
        p = root.matrix_world @ Vector((R_LIMBUS * math.cos(a), R_LIMBUS * math.sin(a), Z_LIMBUS))
        uv = world_to_camera_view(scene, cam, p)
        pts.append((uv.x * scene.render.resolution_x, (1 - uv.y) * scene.render.resolution_y))
    return np.array(pts)


def fill_convex(poly, w, h):
    """Rasterise a convex polygon (pixel centres inside)."""
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    px, py = xs + 0.5, ys + 0.5
    a, b = poly, np.roll(poly, -1, axis=0)
    cross = (b[:, 0, None, None] - a[:, 0, None, None]) * (py - a[:, 1, None, None]) - \
            (b[:, 1, None, None] - a[:, 1, None, None]) * (px - a[:, 0, None, None])
    inside = np.all(cross >= 0, axis=0) | np.all(cross <= 0, axis=0)
    mask = np.zeros((h, w), np.uint8)
    mask[y0:y1 + 1, x0:x1 + 1] = inside * 255
    return mask


def to_nerf(cam_world, train_world):
    return F_TRAIN @ train_world.inverted() @ cam_world


def mat_list(m):
    return [list(map(float, row)) for row in m]


def look_quat(direction):
    return Vector(direction).normalized().to_track_quat("Z", "Y")


def main():
    args = parse_args()
    out = fresh_out_dir(args.out, args.overwrite)
    if out != args.out.resolve():
        print(f"[eye] {args.out} already has data, writing to {out} instead")
    for sub in ("images", "masks", "gt"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    scene = bpy.context.scene
    if args.demo_scene:
        build_demo_scene(scene, args.eye_pos, args.look_at)
    else:
        remove_previous_run()
    setup_render(scene, args)
    root, eye_coll, cornea_objs, rig_objs = build_eye(args, scene)

    eye0 = Vector(args.eye_pos)
    fwd = (Vector(args.look_at) - eye0).normalized()  # eye -> scene / camera
    cam_data = bpy.data.cameras.new("EyeNeRF_Cam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = args.lens
    cam_data.clip_start = 0.01
    cam = link(bpy.data.objects.new("EyeNeRF_Cam", cam_data), scene.collection)
    cam.location = eye0 + fwd * args.cam_dist
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (-fwd).to_track_quat("-Z", "Y")  # look back at the eye
    bpy.context.view_layer.update()
    C_train = cam.matrix_world.copy()
    cam_right, cam_up = C_train.to_3x3() @ Vector((1, 0, 0)), C_train.to_3x3() @ Vector((0, 1, 0))

    W, H = args.res
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    fl_px = args.lens / 36.0 * W

    frames, gt_locs, poses = [], [], []
    for i in range(args.frames):
        for _attempt in range(100):  # resample poses whose limbus leaves the frame
            off = cam_right * rng.uniform(-args.move, args.move) + cam_up * rng.uniform(-args.move, args.move) \
                + fwd * rng.uniform(-args.move_depth, args.move_depth)
            pos = eye0 + off
            to_cam = (cam.location - pos).normalized()
            yaw, pitch = np.radians(rng.uniform(-args.gaze_jitter, args.gaze_jitter, 2))
            gaze = (Matrix.Rotation(yaw, 3, cam_up) @ Matrix.Rotation(pitch, 3, cam_right)) @ to_cam
            root.location = pos
            root.rotation_quaternion = look_quat(gaze)
            bpy.context.view_layer.update()
            poly = limbus_pixels(scene, cam, root)
            lo, hi = poly.min(0), poly.max(0)
            margin = 0.05 * (hi - lo)
            if (lo - margin).min() >= 0 and hi[0] + margin[0] < W and hi[1] + margin[1] < H:
                break
        else:
            sys.exit("Eye keeps leaving the frame: lower --move / --move-depth, or raise --cam-dist.")

        mask = fill_convex(poly, W, H)
        name = f"frame_{i:03d}"
        write_png_gray(out / "masks" / f"{name}.png", mask)

        if args.crop_margin >= 0:
            lo, hi = poly.min(0), poly.max(0)
            pad = (hi - lo) * args.crop_margin
            lo, hi = lo - pad, hi + pad
            scene.render.use_border, scene.render.use_crop_to_border = True, False
            scene.render.border_min_x, scene.render.border_max_x = max(lo[0] / W, 0), min(hi[0] / W, 1)
            scene.render.border_min_y, scene.render.border_max_y = max(1 - hi[1] / H, 0), min(1 - lo[1] / H, 1)
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = args.denoise
        scene.view_settings.exposure = args.exposure
        set_output(scene, "TIFF", "16")
        scene.render.filepath = str(out / "images" / f"{name}.tif")
        print(f"[eye] rendering {name} ({i + 1}/{args.frames})")
        bpy.ops.render.render(write_still=True)

        apex = root.matrix_world @ Vector((0, 0, Z_APEX))
        pc = C_train.inverted() @ apex  # Blender camera coords: x right, y up, z back
        gt_locs.append(np.array([pc.x, -pc.z, pc.y]))  # for coordinate-convention "x,-z,y"
        poses.append({"frame": name, "eye_center_world": list(pos), "gaze_world": list(gaze),
                      "apex_camera_m": [pc.x, -pc.y, -pc.z], "limbus_radius_px": float(np.ptp(poly[:, 0]) / 2)})
        frames.append({"file_path": f"images/{name}.tif", "mask_path": f"masks/{name}.png",
                       "transform_matrix": mat_list(F_TRAIN), "fl_x": fl_px, "order": "left_eye"})

    train = {"fl_x": fl_px, "image_width": W, "image_height": H, "frames": frames}
    (out / "transforms_train.json").write_text(json.dumps(train, indent=2))
    with open(out / "gt_locs.pkl", "wb") as f:
        pickle.dump(gt_locs, f)

    # --- ground truth: the scene from the eye, eye hidden ----------------------------------
    eye_coll.hide_render = True
    for o in rig_objs:
        o.hide_render = True
    gw, gh = args.gt_res
    gcam_data = bpy.data.cameras.new("EyeNeRF_GT")
    gcam_data.sensor_fit = "HORIZONTAL"
    gcam_data.sensor_width = 36.0
    gcam_data.lens = 18.0 / math.tan(math.radians(args.gt_fov) / 2)
    gcam_data.clip_start = 0.01
    gcam = link(bpy.data.objects.new("EyeNeRF_GT", gcam_data), scene.collection)
    gcam.rotation_mode = "QUATERNION"
    scene.camera = gcam
    scene.render.resolution_x, scene.render.resolution_y = gw, gh
    scene.render.use_border = False
    scene.cycles.samples = args.gt_samples
    scene.cycles.use_denoising = True
    scene.view_settings.exposure = 0.0
    set_output(scene, "PNG", "8")
    gfl = gcam_data.lens / 36.0 * gw
    gt_frames = []
    ny, nx = args.gt_grid[0], args.gt_grid[1]
    yaws = np.linspace(-args.gt_spread, args.gt_spread, ny) if ny > 1 else [0.0]
    pitches = np.linspace(-args.gt_spread, args.gt_spread, nx) if nx > 1 else [0.0]
    k = 0
    for pitch in pitches:
        for yaw in yaws:
            d = (Matrix.Rotation(math.radians(yaw), 3, cam_up) @ Matrix.Rotation(math.radians(pitch), 3, cam_right)) @ fwd
            gcam.location = eye0 + fwd * Z_APEX  # at the cornea apex of the rest pose
            gcam.rotation_quaternion = d.to_track_quat("-Z", "Y")
            bpy.context.view_layer.update()
            name = f"view_{k:03d}"
            scene.render.filepath = str(out / "gt" / f"{name}.png")
            print(f"[eye] rendering GT {name}")
            bpy.ops.render.render(write_still=True)
            gt_frames.append({"file_path": f"gt/{name}.png", "fl_x": gfl,
                              "transform_matrix": mat_list(to_nerf(gcam.matrix_world, C_train))})
            k += 1
    test = {"fl_x": gfl, "image_width": gw, "image_height": gh, "frames": gt_frames}
    (out / "transforms_test.json").write_text(json.dumps(test, indent=2))

    # --- sanity checks ------------------------------------------------------------------------
    eye_nerf = F_TRAIN @ C_train.inverted() @ eye0
    info = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "out_dir": str(out),
        "blend_file": bpy.data.filepath or None,
        "cornea_model_m": {"R_apex": R_APEX, "eccentricity": ECC, "height": T_MAX, "limbus_radius": R_LIMBUS,
                           "eyeball_radius": EYEBALL_R, "ior": CORNEA_IOR, "aqueous_ior": AQUEOUS_IOR,
                           "cornea_metallic": args.cornea_metallic},
        "eye_rest_pos_in_nerf_frame": list(eye_nerf),
        "expected": "eye_rest_pos_in_nerf_frame ~= [0, -cam_dist, 0] (camera at origin looking along -Y)",
        "frames": poses,
    }
    (out / "scene_info.json").write_text(json.dumps(info, indent=2))
    print(f"[eye] done -> {out}  (eye in NeRF frame: {[round(v, 4) for v in eye_nerf]})")


main()
