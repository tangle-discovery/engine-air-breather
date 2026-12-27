"""Surfaces and studio light for tools/shot.py. Every look is physical-style: metal base colour, roughness that varies, bump at real scale (0.1 to 5 mm), softly rounded and slightly brighter edges, heat-tint colours from temperature.
Fine texture smaller than about two pixels is left out (it would only be noise), so close-ups show grain, turning marks, layer lines and weave, and wide views show their overall sheen."""
import bpy, math, zlib, numpy as np
from mathutils import Vector
from common import MATERIALS
from glb import TINT, TINT_MIX                       # one table for the pictures and the GLB
def lin(c): return [(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4) for x in c]
#          default finish, roughness spread, coat, grain size mm, grain depth mm
MICRO = {"nickel": ("", .14, 0, .6, .010), "tube": ("", .08, 0, 1.5, .004), "copper": ("", .12, 0, .8, .006), "titanium": ("", .12, 0, .5, .010), "aluminium": ("", .12, 0, .8, .008), "anodised": ("", .06, .15, .3, .008), "stainless": ("", .08, 0, 1.2, .004), "fastener": ("", .10, 0, .5, .008),
         "mirror": ("", .02, 0, 0, 0), "nitride": ("", .03, .5, 0, 0), "niobium": ("", .14, 0, .5, .012), "cmc": ("weave", .15, 0, 1.0, .08), "carbon": ("weave", .06, .8, 0, 0), "zirconia": ("", .08, 0, .35, .03), "goldfoil": ("foil", .10, 0, 0, 0), "silverfoil": ("foil", .10, 0, 0, 0),
         "glassfibre": ("braid", .1, 0, 0, 0), "ptfe": ("", .05, .1, 0, 0), "polyimide": ("", .08, .3, 0, 0), "cable": ("", .08, .1, .4, .01), "bronze": ("", .12, 0, .8, .006), "graphite": ("", .1, 0, .4, .01)}
#       roughness shift, grain factor, anisotropy
FIN = {"machined": (-.08, .3, .55), "lathe": (-.08, .3, .65), "polished": (-.16, 0, 0), "cast": (.17, 6, 0), "printed": (.17, 3.5, 0), "blasted": (.18, 3, 0), "brushed": (0, .5, .7), "coated": (.1, 1, 0), "": (0, 1, 0)}
CUT = {"Inlet": (.24, .40, .60), "Air cooler": (.16, .50, .62), "Compressor and turbine": (.74, .18, .14), "Hydrogen pump": (.80, .30, .16), "Oxygen pump": (.16, .33, .68), "Helium heater": (.88, .50, .12), "Helium loop": (.50, .32, .62), "Rocket chambers": (.82, .38, .20), "Plug nozzle": (.78, .56, .16), "Thrust structure": (.38, .45, .52), "Bypass burners": (.86, .62, .16), "Main pipes and valves": (.30, .54, .40), "Sensors, wiring and control": (.20, .60, .55)}
def is_turned(v, f):
    """True when most of the surface is a surface of revolution about the part's own X axis (it then gets turning marks round the axis)."""
    p = v[f]; n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); a = np.linalg.norm(n, axis=1); c = p.mean(1); r = np.hypot(c[:, 1], c[:, 2]); t = np.abs((-n[:, 1] * c[:, 2] + n[:, 2] * c[:, 1])) / np.maximum(a * r, 1e-9); return bool(a[t < .12].sum() > .62 * a.sum())
def box_uv(me, v, f):
    """Flat projection from the nearest of three sides, in metres: enough for weave and quilting."""
    p = v[f] / 1000; n = np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])).argmax(1); ij = np.array([[1, 2], [0, 2], [0, 1]])[n]; uv = np.take_along_axis(p, ij[:, None, :].repeat(3, 1), 2); L = me.uv_layers.new(name="flat"); L.data.foreach_set("uv", uv.astype(np.float32).ravel())
class Looks:
    def __init__(s, paint, fast=False, px=.5): s.c = {}; s.paint = paint; s.fast = fast; s.px = px           # px = size of a pixel at the subject, mm
    def wants_uv(s, material): return MICRO[MATERIALS[material][4]][0] in ("weave", "foil", "braid")
    def get(s, material, finish, heat, turned=False):
        k = (material, finish, heat, turned)
        if k not in s.c: s.c[k] = s.make(*k)
        return s.c[k]
    def cutface(s, p):
        sh = (.80, .92, 1.04, 1.18)[zlib.crc32(p["id"].encode()) % 4]; k = ("cut", p["group"] if s.paint else p["material"], sh)          # neighbours differ a little in shade, so each part can be told apart
        if k in s.c: return s.c[k]
        m = bpy.data.materials.new("cut"); m.use_nodes = True; N, K = m.node_tree.nodes, m.node_tree.links; b = N["Principled BSDF"]; _, col, met, _, look = MATERIALS[p["material"]]
        if s.paint: b.inputs["Base Color"].default_value = lin([min(1, c * sh) for c in CUT.get(p["group"], (.5, .5, .5))]) + [1]; b.inputs["Roughness"].default_value = .45; b.inputs["Coat Weight"].default_value = .15
        else:                                                                                               # freshly milled: paler than the skin, half of it diffuse so it never goes black
            b.inputs["Base Color"].default_value = lin([min(1, (c * .75 + .25) * (.5 + .5 * sh)) if met > .5 else min(1, c * .9 + .06) for c in col]) + [1]; b.inputs["Metallic"].default_value = .55 if met > .5 else 0; b.inputs["Roughness"].default_value = .42
        s.c[k] = m; return m
    def make(s, material, finish, heat, turned):
        rho, col, met, rough, look = MATERIALS[material]; special, spread, coat, gs, gd = MICRO[look]; dr, gf, an = FIN.get(finish, (0, 1, 0)); m = bpy.data.materials.new(material + finish); m.use_nodes = True; N, K = m.node_tree.nodes, m.node_tree.links; b = N["Principled BSDF"]
        def n(t, **kw): q = N.new(t); [setattr(q, a, v) for a, v in kw.items()]; return q
        def val(x, sock):
            if hasattr(x, "links"): K.new(x, sock)
            else: sock.default_value = x
        def M(op, x, y=0., z=0.): q = n("ShaderNodeMath", operation=op); [val(i, q.inputs[j]) for j, i in enumerate((x, y, z))]; return q.outputs[0]
        def noise(vec, scale, det=3, rough_=.5): q = n("ShaderNodeTexNoise"); q.inputs["Scale"].default_value = scale; q.inputs["Detail"].default_value = det; q.inputs["Roughness"].default_value = rough_; K.new(vec, q.inputs["Vector"]); return q.outputs["Fac"]
        def rng(x, a, c, d, e): q = n("ShaderNodeMapRange"); [val(i, q.inputs[j]) for j, i in enumerate((x, a, c, d, e))]; return q.outputs[0]
        def mix(f, c1, c2, bt="MIX"): q = n("ShaderNodeMix", data_type="RGBA", blend_type=bt); val(f, q.inputs[0]); val(c1, q.inputs[6]); val(c2, q.inputs[7]); return q.outputs[2]
        co = n("ShaderNodeTexCoord").outputs["Object"]; xyz = n("ShaderNodeSeparateXYZ"); K.new(co, xyz.inputs[0]); X, Yy, Z = xyz.outputs; rad = M("SQRT", M("ADD", M("MULTIPLY", Yy, Yy), M("MULTIPLY", Z, Z)))
        big = noise(co, 9, 5); small = noise(co, 45, 4, .6); heights = []                                    # (height in metres)
        see = lambda mm: mm > 2 * s.px                                                                        # is a texture of this size bigger than two pixels?
        ro = rng(big, .3, .7, max(.04, rough + dr - spread * .5), min(1, rough + dr + spread * .7)); ro = M("ADD", ro, rng(small, .5, .75, 0., spread * .35))
        c0, c1 = lin(col) + [1], lin([c * (.80 if met > .5 else .88) for c in col]) + [1]; base = mix(rng(small, .35, .75, 0., .45), c0, c1)
        if gs and see(gs * 1.5): heights.append(M("MULTIPLY", noise(co, 1000 / gs / 2, 2), gd * max(gf, .3) / 1000))
        if finish == "cast" and see(3): heights.append(M("MULTIPLY", noise(co, 160, 3), .10 / 1000))          # slow waviness of a cast skin
        aniso = an and met > .5
        if aniso and special == "":
            cyl = n("ShaderNodeCombineXYZ"); (K.new(X, cyl.inputs[0]), K.new(rad, cyl.inputs[1])) if turned else (K.new(X, cyl.inputs[0]), K.new(M("MULTIPLY", Yy, .02), cyl.inputs[1]), K.new(M("MULTIPLY", Z, .02), cyl.inputs[2])); g = cyl.outputs[0]
            band = noise(g, 260, 4, .65); ro = M("ADD", ro, rng(band, .3, .7, -.035, .05)); base = mix(rng(band, .4, .7, 0., .16), base, c1)
            if see(.9): heights.append(M("MULTIPLY", noise(g, 1400, 2), .0035 / 1000))
            b.inputs["Anisotropic"].default_value = an; tg = n("ShaderNodeTangent", direction_type="RADIAL", axis="X"); K.new(tg.outputs[0], b.inputs["Tangent"])
        if finish == "printed":                                                                               # layers across the part's long axis
            lay = M("SINE", M("MULTIPLY", M("ADD", X, M("MULTIPLY", small, .0006)), 2 * math.pi / .0009))
            if see(.9): heights.append(M("MULTIPLY", lay, .012 / 1000))
            st = n("ShaderNodeCombineXYZ"); K.new(X, st.inputs[0]); lb = noise(st.outputs[0], 330, 3); base = mix(rng(lb, .4, .65, 0., .22), base, c1)
        if special:
            uv = n("ShaderNodeUVMap", uv_map="flat").outputs[0]; q = n("ShaderNodeSeparateXYZ"); K.new(uv, q.inputs[0]); U_, V_ = q.outputs[0], q.outputs[1]
        if special in ("weave", "braid"):
            t = .0022 if special == "weave" else .0014; t = max(t, 1.6 * s.px / 1000) if special == "weave" and t * 1000 > .6 * s.px else t
            if special == "braid": U_, V_ = M("ADD", U_, V_), M("SUBTRACT", U_, V_)
            a, c = M("DIVIDE", U_, t), M("DIVIDE", V_, t); fa, fc = M("FLOOR", a), M("FLOOR", c); over = M("LESS_THAN", M("FLOORED_MODULO", M("ADD", fa, fc), 4 if special == "weave" else 2), 1.5 if special == "weave" else .5)      # 2x2 twill
            pa, pc = M("SINE", M("MULTIPLY", M("SUBTRACT", a, fa), math.pi)), M("SINE", M("MULTIPLY", M("SUBTRACT", c, fc), math.pi)); hgt = M("ADD", M("MULTIPLY", over, pa), M("MULTIPLY", M("SUBTRACT", 1., over), pc))
            if see(t * 1000 * 1.2) or look == "carbon":
                k = 1. if see(t * 1000) else .5; heights.append(M("MULTIPLY", hgt, (.10 if special == "weave" else .25) * k / 1000)); base = mix(M("MULTIPLY", over, .9 * k), lin([c * 2.4 for c in col] if look != "glassfibre" else col) + [1], lin([c * (.7 if look != "glassfibre" else .82) for c in col]) + [1]); ro = M("ADD", ro, M("MULTIPLY", over, .10))
        if special == "foil":                                                                                 # crumpled film over soft quilts, stitched on a 45 mm grid
            sq = .045; wx = M("ADD", U_, M("MULTIPLY", small, .006)); wy = M("ADD", V_, M("MULTIPLY", big, .006)); du, dv = M("ABSOLUTE", M("SINE", M("MULTIPLY", wx, math.pi / sq))), M("ABSOLUTE", M("SINE", M("MULTIPLY", wy, math.pi / sq))); pil = M("POWER", M("MULTIPLY", du, dv), .35); heights.append(M("MULTIPLY", pil, .0030))
            for sc, dp in ((38, .0042), (95, .0016), (260, .0005)):
                if see(600 / sc): vo = n("ShaderNodeTexVoronoi", feature="F1", distance="EUCLIDEAN"); vo.inputs["Scale"].default_value = sc; vo.inputs["Detail"].default_value = 0; ad = n("ShaderNodeVectorMath", operation="ADD"); K.new(co, ad.inputs[0]); nv = n("ShaderNodeTexNoise"); nv.inputs["Scale"].default_value = sc * .7; K.new(co, nv.inputs["Vector"]); sc2 = n("ShaderNodeVectorMath", operation="SCALE"); sc2.inputs["Scale"].default_value = .5 / sc; K.new(nv.outputs["Color"], sc2.inputs[0]); K.new(sc2.outputs[0], ad.inputs[1]); K.new(ad.outputs[0], vo.inputs["Vector"]); heights.append(M("MULTIPLY", vo.outputs["Distance"], dp))
            seam = rng(M("MINIMUM", du, dv), .0, .10, .55, 0.); base = mix(seam, base, lin([c * .45 for c in col]) + [1])
        if heat:                                                                                              # oxide colours; the edge of each band wanders by some tens of kelvin
            at = n("ShaderNodeAttribute", attribute_name="heat").outputs["Fac"]; T = M("ADD", at, M("ADD", rng(big, .25, .75, -45., 45.), rng(small, .25, .75, -22., 22.))); ramp = n("ShaderNodeValToRGB"); cr = ramp.color_ramp; cr.interpolation = "B_SPLINE" if False else "LINEAR"
            while len(cr.elements) < len(TINT): cr.elements.new(.5)
            for e, (t, c) in zip(cr.elements, TINT): e.position = (t - 300) / 900; e.color = lin(c or (1, 1, 1)) + [1]
            K.new(rng(T, 300., 1200., 0., 1.), ramp.inputs["Fac"]); base = mix(TINT_MIX, base, ramp.outputs["Color"], "MULTIPLY"); ro = M("ADD", ro, rng(T, 700., 1100., 0., .16))
        nor = None
        if not s.fast:
            ao = n("ShaderNodeAmbientOcclusion", samples=4); ao.inputs["Distance"].default_value = .010; base = mix(rng(ao.outputs["AO"], .15, .75, .45, 0.), base, lin([c * .42 for c in col]) + [1])
            if special != "foil": bev = n("ShaderNodeBevel", samples=6); bev.inputs["Radius"].default_value = max(.0004, min(.0010, .8 * s.px / 1000)); nor = bev.outputs["Normal"]
            if nor and met > .5: ge = n("ShaderNodeNewGeometry"); dt = n("ShaderNodeVectorMath", operation="DOT_PRODUCT"); K.new(nor, dt.inputs[0]); K.new(ge.outputs["Normal"], dt.inputs[1]); ed = rng(dt.outputs["Value"], .72, .97, .5, 0.); base = mix(ed, base, lin([min(1, c * 1.15 + .10) for c in col]) + [1])          # handled edges are a little brighter
        if heights:
            h = heights[0]
            for q in heights[1:]: h = M("ADD", h, q)
            bp = n("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1; bp.inputs["Distance"].default_value = 1.; K.new(h, bp.inputs["Height"]); nor and K.new(nor, bp.inputs["Normal"]); nor = bp.outputs["Normal"]
        if nor: K.new(nor, b.inputs["Normal"])
        val(base, b.inputs["Base Color"]); val(ro, b.inputs["Roughness"]); b.inputs["Metallic"].default_value = met; b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = .06; return m
def studio(S, at, D, right, span, lo, hi, tune={}):
    """Product photograph on white: big soft boxes and dark cards for the metal to reflect, bright strips along the top and back edges, soft contact shadow on an invisible floor."""
    f_ = lambda k, d: float(tune.get(k, d)); w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; N, K = w.node_tree.nodes, w.node_tree.links; bg = N["Background"]; tc = N.new("ShaderNodeTexCoord"); sep = N.new("ShaderNodeSeparateXYZ"); K.new(tc.outputs["Generated"], sep.inputs[0]); ramp = N.new("ShaderNodeValToRGB"); mr = N.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = -1; K.new(sep.outputs["Z"], mr.inputs["Value"]); K.new(mr.outputs["Result"], ramp.inputs["Fac"]); e = ramp.color_ramp.elements
    e[0].position = 0; e[0].color = (.80, .80, .81, 1); e[1].position = 1; e[1].color = (.30, .31, .33, 1)                       # white floor below, dark horizon, grey ceiling
    for p, c in ((.36, .62), (.46, .10), (.56, .045), (.70, .14)): q = e.new(p); q.color = (c, c, c * 1.04, 1)
    K.new(ramp.outputs["Color"], bg.inputs["Color"]); bg.inputs["Strength"].default_value = f_("world", 1.0)
    def area(d, size, power, sy=None, col=(1, 1, 1), far=1.6):
        l = bpy.data.lights.new("a", "AREA"); l.shape = "RECTANGLE"; l.size = size * span; l.size_y = (sy or size) * span; l.energy = power * span * span * f_("light", 1.0); l.color = col; ob = bpy.data.objects.new("a", l); v = Vector(d).normalized(); ob.location = Vector(at) + v * span * far; ob.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler(); S.collection.objects.link(ob); ob.visible_camera = False
    d, r = Vector(D), Vector(right); u = Vector((0, 0, 1)); d = Vector((d.x, d.y, 0)).normalized() if abs(d.z) < .95 else d
    area(d * .45 - r * .75 + u * 1.25, 1.3, 60, .6, (1, .985, .96)); area(d * .55 + r * 1.25 + u * .30, .32, 20, 1.3, (.94, .97, 1)); area(-d * .9 + r * .1 + u * .95, 1.8, 42, .28); area(d * 1.0 - r * .9 - u * .10, .22, 7, 1.1)
    me = bpy.data.meshes.new("floor"); s = 30 * span; me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)]); f = bpy.data.objects.new("floor", me); f.location = (at[0], at[1], lo[2] - f_("gap", .03) * (hi[2] - lo[2])); f.is_shadow_catcher = True; S.collection.objects.link(f)
    S.view_settings.view_transform = "AgX"
    try: S.view_settings.look = "AgX - Medium High Contrast"
    except Exception: pass
    S.view_settings.exposure = f_("exp", .45)
SHADOW = 1.15
def sky(): w = bpy.data.worlds.new("sky"); w.use_nodes = True; w.node_tree.nodes["Background"].inputs["Color"].default_value = (.8, .8, .8, 1); return w
