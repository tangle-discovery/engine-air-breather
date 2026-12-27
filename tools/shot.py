"""Photograph the engine with Blender Cycles. Run through:  tools/shot  <args>   (sets up libraries and waits for a free render slot)
  --mods a,b      only these modules (default all built)        --only RE / --hide RE   keep / drop parts whose id matches
  --nocover       take the removable covers off                 --cut "t0:t1[:x0:x1]"   remove that angle sector (degrees, counter-clockwise from t0 to t1), repeatable. "0:180" removes the upper half.. etc
  --az --el       camera direction: az 0 = looking at the engine's side from -y... az 90 = from behind the nozzle; el = height, degrees
  --at x,y,z      look-at point mm (default centre of what is shown)      --span mm   width of the picture at that point (default fits everything)
  --explode f     0..1 exploded view         --w --h pixels     --spp samples     --o file.png     --lens mm     --ortho     --paint  (painted cut faces like a museum cutaway)
  --fast          preview: 16 samples, no shadow, no edge rounding or corner darkening; about 1/4 of the work. AUTOMATIC at 48 samples or fewer; --fine turns it off.     --noshadow
  --keep RE       parts whose id matches are not cut (shafts, rotors); --nokeep RE   except these
  --explode with several modules uses the arranged view of tools/explode.py; with one module the builder's own offsets."""
import sys, os, re, resource, json, time, argparse, math
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np, solids
from common import MATERIALS
a = argparse.ArgumentParser(); A = a.add_argument
for k, d in dict(mods="", only="", hide="", keep="", nokeep="", az=25.0, el=18.0, at="", span=0.0, explode=0.0, w=1400, h=0, spp=48, o=R + "/run/looks/shot.png", lens=85.0, threads=0).items(): A("--" + k, type=type(d), default=d)
A("--cut", action="append", default=[]); [A("--" + k, action="store_true") for k in ("nocover", "ortho", "paint", "stats", "fast", "fine", "noshadow")]; A("--tune", default="")
o = a.parse_args(); T0 = time.time(); TU = dict(q.split('=') for q in o.tune.split(',') if q)
if o.spp <= 48 and not o.fine: o.fast = True                       # any preview is a fast one, so that the queue keeps moving
if o.fast: o.spp = min(o.spp, 16)
import bpy, importlib; looks = importlib.import_module(TU.get('looks', 'looks'))
from mathutils import Matrix, Vector
P = solids.metas(o.mods.split(",") if o.mods else None)
if o.explode:                                                     # the arranged view of the whole engine (tools/explode.py); a single module keeps its builder's own offsets
    if len({p["module"] for p in P}) > 1: import explode; explode.apply(P)
P = [p for p in P if (not o.only or re.search(o.only, p["id"])) and not (o.hide and re.search(o.hide, p["id"])) and not (o.nocover and p["cover"])]
if not P: sys.exit("nothing to show")
az, el = math.radians(o.az), math.radians(o.el); H = o.h or int(o.w * .6)
D = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)]); right = np.array([math.cos(az), math.sin(az), 0.]); up = np.cross(D, right)          # D: from target to camera
def frame(lo, hi):
    at = np.array([float(x) for x in o.at.split(",")]) if o.at else (lo + hi) / 2
    if o.span: return at, o.span
    E = np.array([[lo[i] if i0 else hi[i] for i, i0 in enumerate(b)] for b in np.ndindex(2, 2, 2)]) - at; return at, 1.08 * max(2 * np.abs(E @ right).max(), 2 * np.abs(E @ up).max() * o.w / H)
BB = np.array([np.r_[np.array(p["bbox"][:3]) + np.array(p["explode"]) * o.explode, np.array(p["bbox"][3:]) + np.array(p["explode"]) * o.explode] for p in P]); PX = frame(BB[:, :3].min(0), BB[:, 3:].max(0))[1] / o.w
cutters = []; KEEP = re.compile(o.keep) if o.keep else None; NOKEEP = re.compile(o.nokeep) if o.nokeep else None
for c in o.cut:
    q = [float(x) for x in c.split(":")]; t0, t1 = q[0], q[1]; x0, x1 = (q[2], q[3]) if len(q) > 3 else (-500, 6000); d = (t1 - t0) % 360 or 360; n = max(2, int(d // 15)); an = np.radians(t0 + np.linspace(0, d, n + 1)); poly = np.vstack([[0, 0], 5000 * np.stack([np.cos(an), np.sin(an)], 1)])
    import cad; cutters.append((t0, d, x0, x1, (cad.prism(poly, x0, x1) if d < 360 else cad.cyl(5000, x0, x1)).as_original()))          # as_original: gives the cutter an id, by which the fresh faces are recognised
def side(p, z, c):
    """-1: this part is wholly outside the cut, 1: wholly inside (gone), 0: really cut. Exact: a sector is two half-spaces (their union beyond 180 degrees)."""
    t0, d, x0, x1, _ = c; M = np.array(p["M"]); v = z["v"] @ M[:3, :3].T + M[:3, 3]; x = v[:, 0]; e = 1e-4
    if x.max() <= x0 + e or x.min() >= x1 - e: return -1
    if d >= 360: a = [np.ones(1)]
    else: r0, r1 = np.radians(t0), np.radians(t0 + d); a = [v[:, 2] * np.cos(r0) - v[:, 1] * np.sin(r0), v[:, 1] * np.sin(r1) - v[:, 2] * np.cos(r1)]          # > 0 = on the removed side of each plane
    ax = x.min() >= x0 - e and x.max() <= x1 + e
    if d <= 180 or d >= 360: return -1 if any(q.max() <= e for q in a) else 1 if ax and all(q.min() >= -e for q in a) else 0
    return 1 if ax and any(q.min() >= -e for q in a) else -1 if all(q.max() <= e for q in a) else 0
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; L = looks.Looks(o.paint, o.fast, PX); cache = {}; TN = {}
def mk(name, v, f, heat, mats, idx=None, uv=False):
    me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set("co", (v / 1000).astype(np.float32).ravel()); n = len(f); me.loops.add(3 * n); me.loops.foreach_set("vertex_index", f.astype(np.int32).ravel()); me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(n, dtype=np.int32) * 3)
    try: me.polygons.foreach_set("loop_total", np.full(n, 3, np.int32))
    except Exception: pass
    if heat is not None: at = me.attributes.new("heat", "FLOAT", "POINT"); at.data.foreach_set("value", heat.astype(np.float32))
    for m in mats: me.materials.append(m)
    if idx is not None: me.polygons.foreach_set("material_index", idx.astype(np.int32))
    if uv: looks.box_uv(me, v, f)
    me.update(); me.validate(); me.shade_smooth()
    try: me.set_sharp_from_angle(angle=math.radians(33))
    except Exception as e: print("sharp:", e)
    return me
lo, hi = np.full(3, 1e9), np.full(3, -1e9); ncut = gone = 0
for p in P:
    ex = np.array(p["explode"]) * o.explode; M = np.array(p["M"]); bb = np.array(p["bbox"]); z = solids.proto(p["module"], p["proto"]); heat = z.get("heat"); pk = (p["module"], p["proto"]); TN.setdefault(pk, looks.is_turned(z["v"], z["f"])); look = L.get(p["material"], p["finish"], heat is not None, TN[pk]); uv = L.wants_uv(p["material"]); me = None
    if cutters:
        s = None; hit = False; sd = [side(p, z, c) for c in cutters] if not (KEEP and KEEP.search(p["id"]) and not (NOKEEP and NOKEEP.search(p["id"]))) else [-1]
        if 1 in sd: gone += 1; continue
        for (t0, d, x0, x1, C), g in zip(cutters, sd):
            if g < 0: continue
            lt = "lv" in z and p["tris"] > 60000 and PX > .35          # big shapes seen from afar are cut from their light twin (the cooler spirals would need gigabytes otherwise)
            s = solids.solid(p, lt) if s is None else s; k = s - C
            if abs(k.volume() - s.volume()) > 1e-3 * 1e-3 * abs(s.volume()): s = k; hit = True
        if hit:
            if s.is_empty() or s.volume() < 1e-2: gone += 1; continue
            q = s.to_mesh(); v = np.asarray(q.vert_properties)[:, :3].astype(float); f = np.asarray(q.tri_verts); ri = np.asarray(q.run_index) // 3; oid = np.asarray(q.run_original_id); cid = {C.original_id() for *_, C in cutters}; ix = np.zeros(len(f), int)
            for i in range(len(oid)):
                if oid[i] in cid: ix[ri[i]:ri[i + 1]] = 1
            v = (v - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T; h = None
            if heat is not None:
                from scipy.spatial import cKDTree; h = (z["lheat"] if lt else heat)[cKDTree(z["lv" if lt else "v"]).query(v)[1]]
            me = mk(p["id"], v, f, h, [look, L.cutface(p)], ix, uv); ncut += 1
    if me is None:
        k = pk + (p["material"],)
        if k not in cache: cache[k] = mk(p["id"], z["v"], z["f"], heat, [look], uv=uv)
        me = cache[k]
    ob = bpy.data.objects.new(p["id"], me); W = M.copy(); W[:3, 3] = (W[:3, 3] + ex) / 1000; ob.matrix_world = Matrix(W.tolist()); S.collection.objects.link(ob); lo = np.minimum(lo, bb[:3] + ex); hi = np.maximum(hi, bb[3:] + ex)
if lo[0] > hi[0]: sys.exit("everything was cut away")
at, span = frame(lo, hi)
cam = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cam); S.collection.objects.link(co); S.camera = co; cam.lens = o.lens; cam.sensor_width = 36; dist = span / 1000 * o.lens / 36; cam.clip_end = 500; cam.clip_start = dist * .02
if o.ortho: cam.type = "ORTHO"; cam.ortho_scale = span / 1000; dist = 12
co.location = Vector((at / 1000 + D * dist).tolist()); co.rotation_euler = Vector((-D).tolist()).to_track_quat("-Z", "Y").to_euler()
looks.studio(S, at / 1000, D, right, span / 1000, lo / 1000, hi / 1000, TU)
floor = bpy.data.objects['floor']; floor.hide_render = True
S.render.engine = "CYCLES"; S.cycles.samples = o.spp; S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = .02 if o.spp > 100 else .05; S.cycles.use_denoising = True; S.cycles.denoiser = "OPENIMAGEDENOISE"; S.cycles.max_bounces = 8; S.cycles.diffuse_bounces = 3; S.cycles.glossy_bounces = 5
if o.fast: S.cycles.max_bounces = 4; S.cycles.diffuse_bounces = 1; S.cycles.glossy_bounces = 3; S.cycles.adaptive_threshold = .1; S.cycles.adaptive_min_samples = 8
if o.fast or TU.get("dn") == "0": S.cycles.denoising_quality = "FAST"; S.cycles.denoising_prefilter = "FAST"
if "lt" in TU: S.cycles.use_light_tree = TU["lt"] == "1"
if "ad" in TU: S.cycles.use_adaptive_sampling = TU["ad"] == "1"
if "nodn" in TU: S.cycles.use_denoising = False
if "b" in TU: S.cycles.max_bounces = int(TU["b"]); S.cycles.glossy_bounces = min(int(TU["b"]), 5)
S.render.resolution_x, S.render.resolution_y = o.w, H; S.render.film_transparent = True; S.render.image_settings.file_format = "PNG"; S.render.image_settings.color_mode = "RGBA"
if o.threads: S.render.threads_mode = "FIXED"; S.render.threads = o.threads
raw = o.o[:-4] + ".raw.png"; S.render.filepath = raw; t1 = time.time(); C1 = sum(os.times()[:2]); bpy.ops.render.render(write_still=True)
from PIL import Image, ImageFilter
im = Image.open(raw).convert("RGBA"); bg = Image.new("RGB", im.size, (255, 255, 255)); os.remove(raw)
if not (o.fast or o.explode or o.noshadow):                       # soft shadow on a white floor: a second small picture of the bare floor under an even white sky, compared with the same floor without the engine
    for ob in S.objects:
        if ob.type == "MESH" and ob is not floor: ob.visible_camera = False
        if ob.type == "LIGHT": ob.hide_render = True
    S.world = looks.sky(); floor.hide_render = False; floor.is_shadow_catcher = False; mm = bpy.data.materials.new("grey"); S.view_layers[0].material_override = mm; S.view_settings.view_transform = "Raw"; S.view_settings.look = "None"; S.view_settings.exposure = 0
    S.render.film_transparent = False; S.render.image_settings.color_mode = "RGB"; S.cycles.samples = 48; S.cycles.max_bounces = 0; S.cycles.diffuse_bounces = 0; S.cycles.use_adaptive_sampling = False; q = min(1, 700 / o.w); S.render.resolution_x, S.render.resolution_y = int(o.w * q), int(H * q); bpy.ops.render.render(write_still=True)
    g = np.asarray(Image.open(raw).convert("L"), float); os.remove(raw); g = g / max(1., np.percentile(g, 99.5)); yy, xx = np.mgrid[-1:1:g.shape[0] * 1j, -1:1:g.shape[1] * 1j]; fade = np.clip((1 - np.maximum(abs(xx), abs(yy))) / .22, 0, 1); g = 1 - np.clip(looks.SHADOW * (1 - g - .10), 0, .75) * fade * fade * (3 - 2 * fade); g = Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)).resize(im.size, Image.BICUBIC); bg = Image.merge("RGB", (g, g, g))
bg.paste(im, (0, 0), im); bg.save(o.o)
print(f"SHOT {o.o} parts={len(P)} cut={ncut} removed={gone} set-up {t1 - T0:.0f}s render {time.time() - t1:.0f}s span={span:.0f}mm cpu={sum(os.times()[:2]) - C1:.0f}s peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}MB")
