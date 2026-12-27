"""What each kind of part has to stand: pressure, temperature, load, speed, flow, heat. Textbook formulas only; every value is "calculated, not tested".
of(kind record, reasons entry, parts, shapes, ctx) -> list of
  {what, label, value, unit, formula, inputs: [{name, value, unit, from}], source: {title, author, year, link, opened}, status, note}          a value
  {what, label, value: None, status: "not calculated", why_not}                                                                             said openly
Engine state (pressures, temperatures, flows, speeds, thrust) comes from src/calcs.py and is NEVER typed here. Shape numbers come from src/layout.py, from the builder's own dimensions, or are measured on the finished part.
The only numbers written here are material properties (table PROPS, handbook values from memory, marked so) and the constants inside formulas."""
import os, sys, json, re, math
import numpy as np
import layout as L
from common import ROOT, MATERIALS
STATUS = "calculated, not tested"; PI = math.pi
def _s(title, author, year, link="", opened=False, note=""): return dict(title=title, author=author, year=year, link=link, opened=opened, note=note or ("page found by web search but the network here did not let us open it; formula written from memory" if link else "no copy could be opened here; formula written from memory"))
SRC = dict(
 shigley=_s("Shigley's Mechanical Engineering Design", "R. G. Budynas, J. K. Nisbett", 2015), roark=_s("Roark's Formulas for Stress and Strain, 7th edition", "W. C. Young, R. G. Budynas", 2002),
 bartz=_s("A Simple Equation for Rapid Estimation of Rocket Nozzle Convective Heat Transfer Coefficients, Jet Propulsion 27(1)", "D. R. Bartz", 1957, note="the paper itself was not found online; formula written from memory"), sutton=_s("Rocket Propulsion Elements, 9th edition", "G. P. Sutton, O. Biblarz", 2016, "https://www.wiley-vch.de/en/areas-interest/engineering/rocket-propulsion-elements-978-1-118-75365-1"),
 lienhard=_s("A Heat Transfer Textbook, 6th edition", "J. H. Lienhard IV, J. H. Lienhard V", 2024, "https://ahtt.mit.edu/"), zuk=_s("Heat Transfer from Tubes in Crossflow, Advances in Heat Transfer vol. 8", "A. Zukauskas", 1972, "https://doi.org/10.1016/S0065-2717(08)70038-8"), naca=_s("Equations, Tables, and Charts for Compressible Flow, NACA Report 1135", "Ames Research Staff", 1953, "https://ntrs.nasa.gov/citations/19930091059"),
 bearing=_s("Liquid Rocket Engine Turbopump Bearings, NASA SP-8048", "M. F. Butner, R. B. Keller", 1971, "https://ntrs.nasa.gov/citations/19710018535"), gtt=_s("Gas Turbine Theory", "H. I. H. Saravanamuttoo, G. F. C. Rogers, H. Cohen, P. V. Straznicky", 2009), white=_s("Fluid Mechanics", "F. M. White", 2011), bolts=_s("Requirements for Threaded Fastening Systems in Spaceflight Hardware, NASA-STD-5020B", "NASA", 2021, "https://standards.nasa.gov/standard/nasa/nasa-std-5020"))
HB = "handbook value from memory, not looked up"
# material -> E GPa, expansion 1e-6/K, conductivity W/m K, room-temperature yield MPa, usual upper temperature K for long use
PROPS = {"Nickel alloy (Inconel 718)": (200, 13.0, 15, 1030, 920), "Nickel alloy (Inconel 625)": (205, 13.0, 14, 450, 1250), "Copper alloy (GRCop-42)": (115, 18.0, 330, 170, 1000), "Titanium 6Al-4V": (114, 8.6, 7, 880, 670), "Aluminium-lithium 2195": (78, 22.0, 90, 500, 420), "Aluminium 6061 (anodised)": (69, 23.6, 165, 275, 420), "Stainless steel 321": (193, 17.0, 16, 205, 1070), "Steel A286 (fasteners)": (201, 16.5, 15, 660, 970), "Bearing steel 440C": (200, 10.2, 24, 1900, 450),
         "Silicon nitride": (310, 3.0, 27, None, 1300), "Niobium alloy C-103": (90, 8.1, 42, 270, 1640), "Ceramic composite (C/SiC)": (90, 2.5, 15, None, 1900), "Bronze": (110, 18.0, 60, 140, 520), "Graphite": (11, 4.5, 90, None, 700), "PTFE": (0.5, 120.0, .25, None, 530), "Carbon fibre composite": (130, 0.5, 5, None, 420), "Zirconia thermal coating": (50, 10.0, 1.0, None, 1500)}
TENSILE = {5: 14.2, 6: 20.1, 8: 36.6, 10: 58.0, 12: 84.3, 14: 115.0, 16: 157.0, 4: 8.78, 3: 5.03}                     # mm2, stress area of ISO coarse threads
class Need(Exception): """A number the calculation needs is not there. The message becomes the reason shown to the reader."""
class V:
    """A number with its unit and where it came from. x = SI-like working value in the stated unit."""
    def __init__(s, name, x, unit, frm): s.name, s.x, s.unit, s.frm = name, float(x), unit, frm
    def d(s): return dict(name=s.name, value=float(f"{s.x:.4g}"), unit=s.unit, **{"from": s.frm})
def lay(name, x, unit="mm"): return V(name, x, unit, "src/layout.py")
def rec(what, label, value, unit, formula, inputs, src, note="", limit=None):
    r = dict(what=what, label=label, value=float(f"{float(value):.3g}"), unit=unit, formula=formula, inputs=[i.d() for i in inputs], source=SRC[src] if src in SRC else dict(title=src), status=STATUS)
    if note: r["note"] = note
    if limit and float(value) > limit: r["over_limit"] = f"{value / limit:.1f} times {limit:g} {unit}"
    return r
def no(what, label, why): return dict(what=what, label=label, value=None, status="not calculated", why_not=why)
# ---------------------------------------------------------------- formulas (p in bar, lengths mm, stress MPa, force kN, T in K, flow kg/s)
def hoop(p, ri, t, mat, what="load"):
    """Largest pull round a pipe wall under inside pressure: Lame, exact for thin and thick walls."""
    a, b = ri.x, ri.x + t.x; s = p.x * .1 * (b * b + a * a) / (b * b - a * a); y = PROPS.get(mat, (0,) * 5)[3]; return rec(what, "Pull in the wall, round the pipe", s, "MPa", "stress = p (ro^2 + ri^2) / (ro^2 - ri^2)", [p, ri, t], "roark", f"The metal is commonly quoted as holding about {y} MPa at room temperature ({HB}); less when hot." if y else "", limit=y)
def separating(p, r, n, d, what="load"):
    """Force that tries to push a flanged joint apart, shared by its bolts."""
    F = p.x * 1e5 * PI * (r.x * 1e-3) ** 2; A = TENSILE.get(int(d.x)); f = F / n.x; return rec(what, "Pull on each bolt from the pressure in the joint", f / 1e3, "kN", "force per bolt = p x pi r^2 / number of bolts", [p, r, n], "shigley", f"Total force on the joint {F / 1e3:.3g} kN. On the M{int(d.x)} thread area of {A} mm2 that is {f / A:.0f} MPa, before the tightening squeeze. Bolt steel A286 is commonly quoted at about {PROPS['Steel A286 (fasteners)'][3]} MPa ({HB})." if A else f"Total force on the joint {F / 1e3:.3g} kN.", limit=A * PROPS["Steel A286 (fasteners)"][3] / 1e3 if A else None)
def speed_flow(m, rho, r, n=None, what="flow"): A = PI * (r.x * 1e-3) ** 2 * (n.x if n else 1); return rec(what, "Speed of the flow inside", m.x / rho.x / A, "m/s", "speed = mass flow / (density x area x number of passages)" if n else "speed = mass flow / (density x area)", [m, rho, r] + ([n] if n else []), "white")
def rim(rpm, r, what="speed"): return rec(what, "Speed of the outer edge", rpm.x * 2 * PI / 60 * r.x * 1e-3, "m/s", "edge speed = 2 pi x turns per second x radius", [rpm, r], "gtt")
def disc(rpm, a, b, rho, mat):
    """Flat ring disc turning: largest hoop stress, at the bore (a = bore radius, b = outer radius)."""
    w = rpm.x * 2 * PI / 60; nu = .3; k = 1 if a.x > 0 else .5; s = k * (3 + nu) / 4 * rho.x * w * w * ((b.x * 1e-3) ** 2 + (1 - nu) / (3 + nu) * (a.x * 1e-3) ** 2) / 1e6; y = PROPS.get(mat, (0,) * 5)[3]
    return rec("load", "Pull in the disc from its own spin, at the hole" if a.x > 0 else "Pull in the disc from its own spin, at the centre", s, "MPa", "stress = (3 + v)/4 x density x w^2 x (ro^2 + (1 - v)/(3 + v) ri^2)" if a.x > 0 else "stress = (3 + v)/8 x density x w^2 x ro^2", [rpm, a, b, rho], "roark", "A flat disc of constant thickness, v = 0.3; the real disc is shaped, so this is only a scale." + (f" Room-temperature strength about {y} MPa ({HB})." if y else ""), limit=y)
def blade_pull(rpm, m, rcg, A=None):
    w = rpm.x * 2 * PI / 60; F = m.x * w * w * rcg.x * 1e-3; return rec("load", "Pull of one blade on its root" if A is None else "Pull of one blade on its root", F / 1e3, "kN", "force = blade mass x w^2 x radius of the blade's centre of mass", [rpm, m, rcg], "gtt", f"Spread over a root of {A:.0f} mm2 that is {F / A:.0f} MPa." if A else "")
def blade_root(rpm, r0, r1, rho, mat):
    w = rpm.x * 2 * PI / 60; s = rho.x * w * w * ((r1.x * 1e-3) ** 2 - (r0.x * 1e-3) ** 2) / 2 / 1e6; y = PROPS.get(mat, (0,) * 5)[3]; return rec("load", "Pull at the blade roots from spinning", s, "MPa", "stress = density x w^2 x (tip radius^2 - root radius^2) / 2", [rpm, r0, r1, rho], "gtt", "For a blade of constant section; a blade that gets thinner towards the tip has less." + (f" Room-temperature strength about {y} MPa ({HB})." if y else ""))
def dn(rpm, bore): return rec("speed", "Bearing speed number (bore in mm x turns per minute)", bore.x * rpm.x, "mm rpm", "DN = bore x rpm", [bore, rpm], "bearing", "Around 1.5 million is often quoted as the range that rocket pump bearings have run in; a web page quoting NASA material says so, the report itself could not be opened.", limit=1.5e6)
def total_temp(T, M, g): return rec("temperature", "Temperature of the air once it is slowed down", T.x * (1 + (g.x - 1) / 2 * M.x ** 2), "K", "T0 = T (1 + (g - 1)/2 M^2)", [T, M, g], "naca", "Constant heat capacity is assumed, which overstates it somewhat at Mach 5.")
def bartz(pc, cstar, dt, d, Tc, Tw, cp, mu, pr, g, rc, M, label="Heat flowing into the wall"):
    """Bartz closed form. pc bar, c* m/s, diameters mm, mu Pa s, cp J/kg K."""
    G = g.x; m = 1 + (G - 1) / 2 * M.x ** 2; sig = 1 / ((.5 * Tw.x / Tc.x * m + .5) ** .68 * m ** .12); D = dt.x * 1e-3; h = .026 / D ** .2 * mu.x ** .2 * cp.x / pr.x ** .6 * (pc.x * 1e5 / cstar.x) ** .8 * (dt.x / rc.x) ** .1 * (dt.x / d.x) ** 1.8 * sig; Taw = Tc.x * (1 + pr.x ** (1 / 3) * (G - 1) / 2 * M.x ** 2) / m
    return h, Taw, rec("heat", label, h * (Taw - Tw.x) / 1e6, "MW/m2", "q = h (Taw - Tw);  h = 0.026/Dt^0.2 x (mu^0.2 cp/Pr^0.6) x (pc/c*)^0.8 x (Dt/rc)^0.1 x (At/A)^0.9 x sigma", [pc, cstar, dt, d, Tc, Tw, cp, mu, pr, g, rc, M], "bartz", "Known to be good to perhaps 20 to 30 percent at best; no film of cooler gas is assumed.")
def between(Ta, Tb, ha, hb, k, t, side, na, nb):
    """Wall between two streams: heat has to cross film a, wall, film b."""
    R = [1 / ha.x, t.x * 1e-3 / k.x, 1 / hb.x]; q = (Ta.x - Tb.x) / sum(R); Tw = Ta.x - q * R[0] if side == "a" else Tb.x + q * R[2]; return rec("temperature", f"Wall temperature on the {na if side == 'a' else nb} side", Tw, "K", "q = (Ta - Tb) / (1/ha + t/k + 1/hb);  Tw = Ta - q/ha" if side == "a" else "q = (Ta - Tb) / (1/ha + t/k + 1/hb);  Tw = Tb + q/hb", [Ta, Tb, ha, hb, k, t], "lienhard")
def endload(p, r, label="Push along the axis from the pressure"): return rec("load", label, p.x * 1e5 * PI * (r.x * 1e-3) ** 2 / 1e3, "kN", "force = p x pi r^2", [p, r], "shigley")
def buckle(F, E, ro, ri, l):
    I = PI / 4 * ((ro.x * 1e-3) ** 4 - (ri.x * 1e-3) ** 4); Pc = PI ** 2 * E.x * 1e9 * I / (l.x * 1e-3) ** 2; return rec("load", "Times the load could grow before the tube would bow sideways", Pc / (F.x * 1e3), "times", "critical load = pi^2 E I / length^2, divided by the load", [F, E, ro, ri, l], "roark", f"Critical load {Pc / 1e3:.3g} kN, both ends free to turn.")
def axial(F, ro, ri): A = PI * (ro.x ** 2 - ri.x ** 2); return rec("load", "Push or pull along the tube, as stress", F.x * 1e3 / A, "MPa", "stress = force / wall area", [F, ro, ri], "shigley")
def grow(mat, l, dT, label="How much longer it gets when hot"): a = V("expansion", PROPS[mat][1], "1e-6/K", HB); return rec("temperature", label, a.x * 1e-6 * l.x * dT.x, "mm", "growth = expansion x length x temperature rise", [a, l, dT], "roark")
# ---------------------------------------------------------------- the engine's state, read from src/calcs.py
SYN = {"PLUG_H2_IN": "COOL_RING_IN", "BYPFUEL_0": "HXB_H2_OUT"}                      # fed from the same warm hydrogen line
class Context:
    items, shapes = [], []                                   # all built parts and their shapes, set by tools/explain.py
    def __init__(s):
        s.K, s.err, s.C, s.mods = {}, "", None, {}; J = f"{ROOT}/checks/calcs.json"; src = f"{ROOT}/src/calcs.py"
        try:
            if os.path.exists(J) and not (os.path.exists(src) and os.path.getmtime(src) > os.path.getmtime(J)): s.K = json.load(open(J))          # already worked out, by build.py for example: not done again
            elif os.path.exists(src): import calcs; s.K = calcs.run()
            else: s.err = "the engine calculation (src/calcs.py) is not there yet"
        except Exception as e:
            s.err = f"src/calcs.py stopped with {type(e).__name__}"
            if os.path.exists(J): s.K, s.err = json.load(open(J)), ""
        sys.path.append(f"{ROOT}/tools/pylib")
        try: from CoolProp.CoolProp import PropsSI; s.C = type("Tables", (), dict(CP=staticmethod(PropsSI), HAVE=True))
        except Exception: pass
        s.S, s.M, s.R = s.K.get("states", {}), s.K.get("metrics", {}), s.K.get("speeds", {})
    def m(s, key, name, unit="", scale=1.0):
        v = s.M.get(key) or s.K.get("assumed", {}).get(key)
        if not v or v.get("value") is None: raise Need(s.err or f"src/calcs.py does not give '{key}'")
        return V(name, v["value"] * scale, unit or v["unit"], f"src/calcs.py: {key}")
    def mod(s, name):
        if name not in s.mods:
            try: s.mods[name] = __import__(name)
            except Exception as e: s.mods[name] = None
        return s.mods[name]
    def g(s, mod, attr, name, unit="mm", f=lambda x: x):
        M = s.mod(mod)
        if M is None or not hasattr(M, attr): raise Need(f"src/{mod}.py no longer has the dimension {attr}")
        return V(name, f(getattr(M, attr)), unit, f"src/{mod}.py: {attr}")
    def states(s, *names):
        L_ = [(k, v) for n in names for q in dict.fromkeys((n, SYN.get(n, n))) for k, v in s.S.items() if k.split(":", 1)[1] == q]
        if not L_: raise Need(s.err or f"src/calcs.py has no state called {names[0]}")
        return L_
    def p(s, *n): k, v = max(s.states(*n), key=lambda q: q[1]["p_Pa"]); return V("pressure " + mode(k), v["p_Pa"] / 1e5, "bar", f"src/calcs.py: state {k}")
    def T(s, *n, low=False): k, v = (min if low else max)(s.states(*n), key=lambda q: q[1]["T_K"]); return V("temperature " + mode(k), v["T_K"], "K", f"src/calcs.py: state {k}")
    def flow(s, *n): k, v = max(s.states(*n), key=lambda q: q[1]["mdot_kg_s"]); return k, v, V("mass flow " + mode(k), v["mdot_kg_s"], "kg/s", f"src/calcs.py: state {k}")
    def rho(s, k, v):
        f = v["fluid"]; p, T = v["p_Pa"], v["T_K"]
        if f in ("hydrogen", "helium", "oxygen", "air") and s.C and getattr(s.C, "HAVE", False): return V("density", s.C.CP("D", "T", T, "P", p, f.capitalize()), "kg/m3", f"CoolProp fluid tables at state {k}")
        W = {"hydrogen": 2.016, "helium": 4.003, "air": 28.97}.get(f) or (s.M.get("hot_gas_molar_mass") or {}).get("value")
        if not W or f == "oxygen": raise Need("no density for this fluid here")
        return V("density", p * W / (8314.46 * T), "kg/m3", f"ideal gas law at state {k}")
def mode(k): return dict(air="in air-breathing mode", rocket="in rocket mode").get(k.split(":")[0], "")
def is_chosen(ctx, key): return key in ctx.K.get("assumed", {})
BAL = "Follows from the chosen outlet pressures and losses and the heat and work balance of the whole engine in src/calcs.py"
def P_(ctx, *n, label="Pressure inside"): v = ctx.p(*n); return rec("pressure", label, v.x, "bar", "from the engine balance: chosen pump or compressor outlet less the assumed losses up to this point", [v], "Engine balance of this project, src/calcs.py (formulas and sources listed there)")
def T_(ctx, *n, low=False, label=None, note=""):
    v = ctx.T(*n, low=low); return rec("temperature", label or "Temperature of what flows through it", v.x, "K", "from the engine balance: heat added = mass flow x change of heat content", [v], "Engine balance of this project, src/calcs.py (formulas and sources listed there)", note or f"{v.x - 273.15:.0f} degrees Celsius. The metal settles near this where the outside is not cooled.")
# ---------------------------------------------------------------- numbers read off the finished shape
MS = "measured on the finished part"
def bore(sh, wall=0):
    """Radius of the main round opening: the most usual distance straight across the inside."""
    v = np.array([q for q in sh["void"] if q > max(3.0, 2.5 * wall)])
    if len(v) < 6: raise Need("this part has no plain round opening to measure")
    h = np.histogram(np.log(v), bins=np.arange(np.log(v.min()) - .02, np.log(v.max()) + .06, .04)); i = int(np.argmax(h[0])); c = v[(np.log(v) >= h[1][i]) & (np.log(v) <= h[1][i + 1])]; return V("inside radius", float(np.median(c)) / 2, "mm", MS)
def wall(sh, q=.5): w = sorted(sh["wall_area"]); return V("wall thickness", w[int(q * (len(w) - 1))], "mm", MS)
def outer(sh): s = sh["size"]; b = sorted(s); pair = min(((abs(a - c), max(a, c)) for i, a in enumerate(b) for c in b[i + 1:]), key=lambda x: x[0]); return V("outside radius", pair[1] / 2, "mm", MS)
def inner(sh): r = [x for x in sh["radii"]["mid"] if x > .5] or [0]; return V("hole radius", min(r), "mm", MS)
def dens(p): return V("density of the metal", MATERIALS[p["material"]][0], "kg/m3", "src/common.py")
def mass(p, sh): return V("mass", sh["volume"] * 1e-9 * MATERIALS[p["material"]][0], "kg", "measured volume x density")
def centre(p): b = np.array(p["bbox"]); return (b[:3] + b[3:]) / 2
def group_ring(p, parts):
    """The other bolts of the same joint: same id without its last number. Returns count and radius of their circle."""
    s = re.sub(r"_?\d+$", "", p.get("id0", p["id"])); q = [centre(x) for x in parts if re.sub(r"_?\d+$", "", x["id"]) == s]; q = np.array(q); c = q.mean(0); r = np.linalg.norm(q - c, axis=1); return len(q), float(np.median(r)), float(np.ptp(r)), s
def thread(sh):
    """Thread size from the usual thickness of the part, which for a bolt is its shank (12 or 24 flats measure 97 to 100 percent of the size)."""
    w = wall(sh).x; k = [d for d in TENSILE if .955 * d <= w <= 1.005 * d]
    if not k: raise Need("the thread size could not be read off the shape")
    return V("thread size", k[0], "mm", MS)
def bolted(ctx, p, sh, parts, *state, r=None):
    n, R_, spread, _ = group_ring(p, parts); d = thread(sh)
    if n < 3 or spread > .15 * R_: raise Need("these bolts do not sit on one circle, so no simple share of a pressure load can be given")
    return separating(ctx.p(*state), r or V("radius the pressure acts on (inside the bolt circle)", R_ - d.x, "mm", MS), V("bolts in the joint", n, "", "counted"), d)
def shear(F, d, planes, label="Shear in the pin"): A = planes.x * PI / 4 * d.x ** 2; return rec("load", label, F.x * 1e3 / A, "MPa", "stress = force / (number of cut planes x pi d^2 / 4)", [F, d, planes], "shigley")
def cage(rpm, d, D, a=0.0, what="Speed of the balls or rollers round the shaft"): return rec("speed", what, rpm.x / 2 * (1 - d.x / D.x), "rpm", "cage speed = shaft speed / 2 x (1 - ball diameter / pitch diameter)", [rpm, d, D], "shigley", "They roll, so they go round at a little less than half the shaft speed.")
def weight(ctx, m, n, what): return rec("load", "Weight each one carries with the engine standing still", m.x * 9.80665 / n.x / 1e3, "kN", "weight share = mass x 9.81 / number of supports", [m, n], "shigley", what + " Loads from flight and vibration are not known for a display concept and are not guessed.")
def pipe_set(ctx, p, sh, *state, n=None, r=None, t=None):
    out = [P_(ctx, *state), T_(ctx, *state)]; t = t or wall(sh); r = r or bore(sh, t.x); out.append(hoop(ctx.p(*state), r, t, p["material"]))
    try: k, v, m = ctx.flow(*state); out.append(speed_flow(m, ctx.rho(k, v), r, n))
    except Need: pass
    return out
# ---------------------------------------------------------------- which part stands what. Patterns look at the PART id, so they do not care how the builder groups kinds.
RULES = []
def rule(pat):
    def w(f): RULES.append((re.compile(pat), f)); return f
    return w
def of(x, e, parts, shapes, ctx):
    """Conditions of a kind: worked out for each different part of it; the hardest case is kept and named."""
    best, seen, why = {}, {}, []
    for p, sh in zip(parts, shapes):
        key = (p["proto"], re.sub(r"\d+$", "", p["id"]))
        if key in seen: continue
        seen[key] = 1
        rid = re.sub(r"_\d+(?=_[a-z])", "", p["id"]).replace("lines_h2_", "lines_h_").replace("_h2_", "_h_"); p = dict(p, id=rid, id0=p["id"])
        for rx, f in RULES:
            if not rx.search(rid): continue
            try: got = f(p, sh, parts, ctx) or []
            except Need as n: got = [no("load", "Load", str(n))]
            for g in got:
                k = (g["what"], g["label"]); b = best.get(k)
                if b is None or (g["value"] is not None and (b[0]["value"] is None or abs(g["value"]) > abs(b[0]["value"]))): best[k] = (g, p)
            break
    out = []
    for g, p in best.values():
        if len(seen) > 1 and g["value"] is not None and len(parts) > 1: g = dict(g, worst_case=p["name"])
        out.append(g)
    if any(g["value"] is not None for g in out): out = [g for g in out if g["value"] is not None or g["what"] not in {q["what"] for q in out if q["value"] is not None}]
    for o in out:                                          # hotter surroundings than the metal is normally used in: said openly
        lim = min(PROPS[p["material"]][4] for p in parts) if all(p["material"] in PROPS for p in parts) else None
        if o["what"] == "temperature" and o["value"] and lim and o["value"] > lim and "over_limit" not in o and re.search(r"what flows|air (beside|inside|that|in the duct)|settles at", o["label"]): o["over_limit"] = f"{o['value'] / lim:.1f} times the {lim} K up to which this material is usually used (from memory); it needs a shield, a coating or cooling"
    have = {o["what"] for o in out}
    for w in e.get("conditions_wanted", []) or ([] if out else ["load"]):
        if w not in have: out.append(no(w, w.capitalize(), ctx.err or WHYNOT.get(w, "") or "no honest hand formula fits this part")); have.add(w)
    return out
WHYNOT = dict(load="Its load comes from vibration, tightening or handling, which a display concept does not define; a number here would be a guess.", speed="Its speed depends on how it is operated, which is not defined here.", temperature="It sits outside the flow paths; its temperature depends on heat leaking through its neighbours, which needs a full heat model that was not made.", pressure="It does not hold a pressure that the engine balance gives.", flow="The flow split at this spot is not calculated.")
# ---- main pipes, seals and bolts at the named joints
def port_of(i):
    s = re.sub(r"^(lines|heat|pumps|cool|core|chambers|byp)_(seal|bolt)_", "", i); s = re.sub(r"_\d+$", "", s).upper(); s = re.sub(r"^H_", "H2_", s); s = re.sub(r"_H_", "_H2_", s)
    if s not in L.P: raise Need(f"no joint called {s} in src/layout.py")
    return s, L.P[s]
@rule(r"^lines_seal_")
def _(p, sh, parts, c): n, q = port_of(p["id"]); r = V("bore of the joint", q["ri"], "mm", f"src/layout.py: {n}"); P = c.p(n); return [P_(c, n, label="Pressure it holds back"), T_(c, n, label="Temperature at the joint"), rec("load", "Force trying to push the joint open at the seal", P.x * 1e5 * PI * (outer(sh).x * 1e-3) ** 2 / 1e3, "kN", "force = p x pi r^2", [P, outer(sh)], "shigley")]
@rule(r"^lines_bolt_")
def _(p, sh, parts, c): n, q = port_of(p["id"]); N, D = q["fl"][2], q["fl"][3]; f = f"src/layout.py: {n}"; return [separating(c.p(n), V("radius the pressure acts on (pipe outside)", q["ro"], "mm", f), V("bolts in the joint", N, "", f), V("thread size", D, "mm", f)), T_(c, n, label="Temperature of the fluid beside it")]
LINES = [(r"^lines_he_hot_link", ("HE_HOT_OUT",)), (r"^lines_he_cold_link", ("CIRC_OUT",)), (r"^lines_he_drop", ("TURB_HE_IN",)), (r"^lines_he_ba", ("HXB_HE_OUT",)), (r"^lines_he_ac", ("HXA_HE_OUT",)), (r"^lines_h_ab", ("HXA_H2_OUT",)), (r"^lines_h_main", ("H2_PUMP_OUT",)), (r"^lines_sup", ("HXB_H2_OUT",)), (r"^lines_cool", ("COOL_RING_IN",)), (r"^lines_plug", ("PLUG_H2_IN",)), (r"^lines_exh_h", ("H2_TURB_OUT",)), (r"^lines_exh_lox", ("LOX_TURB_OUT",)), (r"^lines_exh_m", ("HTR_H2_IN",)),
         (r"^lines_fuel_ring", ("BYPFUEL_0",)), (r"^lines_h_inlet", ("H2_PUMP_IN",)), (r"^lines_lox_inlet", ("LOX_PUMP_IN",)), (r"^lines_(lox_valve)", ("LOX_PUMP_OUT",)), (r"^lines_fuel_valve", ("H2_PUMP_OUT",)), (r"^lines_lox(_\d+)?$", ("LOX_PUMP_OUT",)), (r"^lines_(trim|ctl)", ("HTR_LOX_IN",)), (r"^lines_gas_", ("HTR_GAS_OUT",)), (r"^lines_air_", ("AIR_OUT_0",)), (r"^lines_(wrap|band|clip|clamp)_h_(main|ab)", ("H2_PUMP_OUT",))]
def lbore(p, sh, t=0):
    """Bore of a main pipe: from its named joint when the shape agrees that such an opening is there, else measured."""
    s = SYN.get(line_state(p["id"])[0]) and line_state(p["id"])[0] or line_state(p["id"])[0]; ri = L.P[s]["ri"]
    return V("inside radius", ri, "mm", f"src/layout.py: {s}") if any(abs(v - 2 * ri) < .05 * 2 * ri for v in sh["void"]) else bore(sh, t)
def line_state(i):
    for rx, s in LINES:
        if re.search(rx, i): return s
    raise Need("this pipe is not in the engine balance")
@rule(r"^lines_\w*(spring)")
def _(p, sh, parts, c): return [T_(c, *line_state(p["id"]), label="Temperature of the fluid in the valve"), no("load", "Spring force", "The force depends on how far it is squeezed when fitted; that travel is not fixed in this concept.")]
@rule(r"^lines_\w*(piston|cylinder|cap|housing|rack|pinion|end_|tie|motor|gear|sensor|nut|yoke|stem|shaft|bush|bonnet)")
def _(p, sh, parts, c):
    s = line_state(p["id"]); o = [T_(c, *s, label="Temperature of the fluid in the valve")]
    if re.search("bonnet|_cap", p["id"]) and "valve_cap" not in p["id"]: o += [P_(c, *s), endload(c.p(*s), V("radius the pressure acts on", outer(sh).x * .6, "mm", "0.6 x outside radius, inside its bolts (" + MS + ")"), "Push on it from the pressure inside the valve")]
    elif re.search("bush|stem|shaft", p["id"]): o += [P_(c, *s, label="Pressure beside it")]
    else: o += [no("load", "Load from the drive", "The pressure or motor torque that works the valve is not chosen in this concept, so the force on its drive cannot be calculated.")]
    return o
@rule(r"^lines_\w*(poppet|needle|seat|disc|ball)")
def _(p, sh, parts, c):
    s = line_state(p["id"]); r = V("radius the pressure acts on", outer(sh).x if not re.search("ball|seat", p["id"]) else inner(sh).x if "seat" in p["id"] else L.P[s[0]]["ri"], "mm", MS); return [P_(c, *s, label="Pressure it shuts against"), T_(c, *s, low=True), endload(c.p(*s), r, "Push on it when shut")]
@rule(r"^lines_\w*(packing|gland|piston_ring|air_seal)")
def _(p, sh, parts, c): s = line_state(p["id"]); return [P_(c, *s, label="Pressure it holds back"), T_(c, *s)]
@rule(r"^lines_(wrap|band)")
def _(p, sh, parts, c): return [T_(c, *line_state(p["id"]), low=True, label="Temperature of the pipe under it", note="So cold that bare metal would freeze the air around it and grow ice; the blanket is there to slow that."), no("load", "Load", WHYNOT["load"])]
@rule(r"^lines_\w*(braid)")
def _(p, sh, parts, c): s = line_state(p["id"]); r = V("inside radius", L.P[s[0]]["ri"], "mm", f"src/layout.py: {s[0]}"); return [T_(c, *s, label="Temperature of what flows inside the bellows"), endload(c.p(*s), r, "Pull it takes along the axis so that the soft bellows is not stretched")]
@rule(r"^lines_\w*(flange)")
def _(p, sh, parts, c): s = line_state(p["id"]); r = V("inside radius", L.P[s[0]]["ri"], "mm", f"src/layout.py: {s[0]}"); return [P_(c, *s), T_(c, *s), endload(c.p(*s), r, "Force trying to pull the joint apart")]
@rule(r"^lines_\w*(bellows|link|he_drop)")
def _(p, sh, parts, c):
    s = line_state(p["id"]); r = V("inside radius", L.P[s[0]]["ri"], "mm", f"src/layout.py: {s[0]}")
    if "valve" in p["id"] and "air_valve" not in p["id"]: return [P_(c, *s, label="Pressure outside it"), T_(c, *s)]
    return pipe_set(c, p, sh, *s, r=r) + [endload(c.p(*s), r, "Force trying to stretch it lengthways")]
@rule(r"^lines_\w*body|^lines_air_valve")
def _(p, sh, parts, c): s = line_state(p["id"]); return [P_(c, *s), T_(c, *s, low=True)]
@rule(r"^lines_air_(front|rear)")
def _(p, sh, parts, c): q = L.P["AIR_OUT_0"]; return pipe_set(c, p, sh, "AIR_OUT_0", r=lay("bore radius", q["ri"]), t=lay("wall thickness", q["ro"] - q["ri"]))
@rule(r"^lines_")
def _(p, sh, parts, c):
    s = line_state(p["id"]); o = pipe_set(c, p, sh, *s, r=lbore(p, sh, 2)); split = re.search(r"_(sup|plug|fuel_ring)", p["id"])           # these carry only a share of the flow at the joint
    return [q for q in o if q["what"] != "flow"] + [no("flow", "Flow speed", "It carries only a share of the flow; how the hydrogen splits here is not fixed in the engine balance.")] if split else o
@rule(r"^$")
def _(p, sh, parts, c): return []
# ---- air cooler
def drum_he(c): return c.p("HE_COLD_IN", "HE_HOT_OUT")
@rule(r"^cool_module")
def _(p, sh, parts, c):
    ri = c.g("cooler", "ID", "tube inside radius", f=lambda d: d / 2); t = V("tube wall", (c.mod("cooler").OD - c.mod("cooler").ID) / 2, "mm", "src/cooler.py: OD, ID"); ta, th = c.T("plenum"), c.T("HE_HOT_OUT"); k = V("heat conduction of the alloy", PROPS[p["material"]][2], "W/m K", HB)
    return [P_(c, "HE_COLD_IN", label="Helium pressure inside the tubes"), T_(c, "plenum", label="Temperature of the air that meets the outer tubes"), hoop(c.p("HE_COLD_IN"), ri, t, p["material"]), between(ta, th, c.m("cooler_air_coefficient", "heat passed by the air film"), c.m("cooler_helium_coefficient", "heat passed by the helium film"), k, t, "a", "air", "helium"),
            rec("heat", "Heat all 96 modules take out of the air each second", c.m("cooler_heat", "").x / 1e6, "MW", "heat = effectiveness x smaller heat capacity flow x (air in - helium in)", [c.m("cooler_effectiveness", "effectiveness"), ta, c.T("HE_COLD_IN")], "zuk", "Film coefficients from Zukauskas for tubes in a cross stream; see CALCS.md.")]
@rule(r"^cool_hot_manifold")
def _(p, sh, parts, c): return pipe_set(c, p, sh, "HE_HOT_OUT")[:3] + [no("flow", "Flow speed", WHYNOT["flow"])]
@rule(r"^cool_cold_manifold")
def _(p, sh, parts, c): return pipe_set(c, p, sh, "HE_COLD_IN")[:3] + [no("flow", "Flow speed", WHYNOT["flow"])]
@rule(r"^cool_rod|^cool_tie_rod")
def _(p, sh, parts, c): return [T_(c, "plenum", label="Temperature of the air around it"), no("load", "Pull in the rod", "It clamps the four stages together; the tightening is not chosen in this concept.")]
@rule(r"^cool_(front_plate|mid_plate|rear_plate)")
def _(p, sh, parts, c): return [T_(c, "plenum", label="Temperature of the air at the outer edge of the drum"), T_(c, "CORE_AIR_IN", label="Temperature of the air at the inner edge")] + ([hoop_header(c)] if "rear_plate" in p["id"] else []) + [air_push(c)]
def hoop_header(c): return hoop(c.p("HE_COLD_IN"), c.g("cooler", "RHB", "header tube inside radius"), V("header tube wall", c.mod("cooler").RH - c.mod("cooler").RHB, "mm", "src/cooler.py: RH, RHB"), "Nickel alloy (Inconel 625)")
def air_push(c): d = c.m("cooler_air_pressure_drop", "pressure the air loses through the tubes", "bar", 1e-5); A = c.g("cooler", "RHO", "radius of the drum"); H = V("length of the drum", c.mod("cooler").NSTAGE * c.mod("cooler").LM, "mm", "src/cooler.py: NSTAGE, LM"); return rec("load", "Inward push of the air on the whole tube drum", d.x * 1e5 * 2 * PI * A.x * H.x * 1e-6 / 1e3, "kN", "force = pressure loss x 2 pi radius x length", [d, A, H], "shigley", "Added up all the way round; it balances itself, but it loads the cage.")
@rule(r"^cool_front_bulkhead")
def _(p, sh, parts, c): return [P_(c, "plenum", label="Air pressure in the space around the drum"), T_(c, "plenum", label="Temperature of the air beside it"), endload(c.p("plenum"), lay("radius of the wall", L.RA_IN), "Largest push on it from the air pressure")]
@rule(r"^cool_rear_bulkhead")
def _(p, sh, parts, c): return [P_(c, "plenum", label="Air pressure in the space around the drum"), T_(c, "plenum", label="Temperature of the air beside it"), endload(c.p("plenum"), lay("casing inside radius", L.RA_OUT), "Largest push on it from the air pressure"), rec("load", "Rocket thrust that passes through it", c.m("vacuum_thrust_ideal_plug", "").x / 1e3, "kN", "from the engine balance: exhaust speed x mass flow + exit pressure x exit area", [c.m("vacuum_thrust_ideal_plug", "largest possible thrust in vacuum")], "sutton", "Upper bound, with no losses at all.")]
@rule(r"^cool_(case_front|case_cage|case_rear)$")
def _(p, sh, parts, c): t = lay("casing wall", L.RA_OUT_OD - L.RA_OUT); return [P_(c, "plenum"), T_(c, "plenum", label="Temperature of the air inside it"), hoop(c.p("plenum"), lay("casing inside radius", L.RA_OUT), t, p["material"])]
@rule(r"^cool_hatch")
def _(p, sh, parts, c): s = sh["size"]; P = c.p("plenum"); a, b = V("length", s[0], "mm", MS), V("width", s[1], "mm", MS); return [P_(c, "plenum"), rec("load", "Outward push of the air on one hatch", P.x * 1e5 * a.x * b.x * 1e-6 / 1e3, "kN", "force = p x length x width", [P, a, b], "shigley", "Slightly high, because the rim outside the seal is counted too."), T_(c, "plenum", label="Temperature of the air behind its heat shield")]
@rule(r"^cool_shield")
def _(p, sh, parts, c): return [T_(c, "plenum", label="Temperature of the air it faces"), no("load", "Load", "Air pressure is the same on both sides of it, so it carries almost nothing.")]
@rule(r"^cool_core_duct")
def _(p, sh, parts, c): q = L.P["CORE_AIR_IN"]; return pipe_set(c, p, sh, "CORE_AIR_IN", r=lay("bore radius", q["ri"]), t=lay("wall thickness", q["ro"] - q["ri"]))
@rule(r"^cool_bypass_mouth")
def _(p, sh, parts, c): q = L.P["BYP_0"]; return pipe_set(c, p, sh, "BYP_0", r=lay("bore radius", q["ri"]), t=wall(sh))
@rule(r"^cool_(case_bolt|hub_bolt)")
def _(p, sh, parts, c): return [bolted(c, p, sh, parts, "plenum"), T_(c, "plenum", label="Temperature of the air inside the joint")]
def eng_mass(parts_all): return None
@rule(r"^cool_(trunnion|lug)")
def _(p, sh, parts, c): return [no("load", "Load", "These carry the engine's own weight and handling loads. The full engine mass is in checks/report.json, but how it is hung or shaken is not defined in a display concept.")]
@rule(r"^cool_(frost|purge|drain)")
def _(p, sh, parts, c): return [P_(c, "plenum", label="Air pressure around it"), T_(c, "plenum", label="Temperature of the air around it"), no("flow", "Flow", "Its flow is not part of the engine balance.")]
# ---- compressor and turbine
def rpm(c, k="main_shaft"):
    if k not in c.R: raise Need(c.err or f"src/calcs.py gives no speed for the {k.replace('_', ' ')}")
    return V("shaft speed", c.R[k], "rpm", f"src/calcs.py: speeds {k}")
def spin(c, p, sh, R=None, k="main_shaft"):
    w = R or rpm(c, k); a, b = inner(sh), outer(sh); return [rec("speed", "Turning speed", w.x, "rpm", "speed = chosen blade tip speed / (2 pi x tip radius)" if k == "main_shaft" else "speed = wheel edge speed / (2 pi x wheel radius)", [w], "gtt"), rim(w, b), disc(w, a, b, dens(p), p["material"])]
def core_blades(p, sh, c, hub_, tip_, rows):
    w = rpm(c); return [rec("speed", "Turning speed", w.x, "rpm", "speed = chosen blade tip speed / (2 pi x tip radius)", [w], "gtt"), rim(w, tip_), blade_root(w, hub_, tip_, dens(p), p["material"])]
@rule(r"^core_rotor_blades")
def _(p, sh, parts, c): M = c.mod("core"); i = int(re.search(r"(\d+)", p["id0"]).group(1)) - 1; x = M.XS[i]; return core_blades(p, sh, c, V("blade root radius", M.hub(x), "mm", "src/core.py: hub()"), V("blade tip radius", M.tip(x), "mm", "src/core.py: tip()"), 0) + [air_T(c, i / 5)]
def air_T(c, s, label="Temperature of the air here"): a, b = c.T("CORE_AIR_IN"), c.T("AIR_OUT_0"); f = V("share of the way through the compressor", s, "", "stage number"); return rec("temperature", label, a.x + (b.x - a.x) * s, "K", "T = T in + share x (T out - T in)", [a, b, f], "gtt", "Equal temperature rise in every stage is assumed.")
@rule(r"^core_turb_blades")
def _(p, sh, parts, c):
    r = sorted(x for x in sh["radii"]["own"] if x > 5); b = outer(sh); a = V("blade root radius", max(b.x - 25, inner(sh).x), "mm", "outside radius less 25 mm blade height; to be read from src/core.py"); m = c.m("turbine_stage_loading", "x"); q = inner(sh); return core_blades(p, sh, c, V("root radius (inside of the blade ring)", q.x, "mm", MS), b, 0) + [T_(c, "TURB_HE_IN", label="Temperature of the helium that drives it")]
@rule(r"^core_(disc|turb_disc)")
def _(p, sh, parts, c): i = int(re.search(r"(\d+)", p["id0"]).group(1)) - 1; return spin(c, p, sh) + [air_T(c, i / 5) if "turb" not in p["id"] else T_(c, "TURB_HE_IN", label="Temperature of the helium at its rim")]
@rule(r"^core_(speed_wheel|rear_nut|front_nut|comp_nut|rear_sleeve|seal_sleeve)")
def _(p, sh, parts, c): return spin(c, p, sh)
@rule(r"^core_shaft")
def _(p, sh, parts, c):
    w = rpm(c); W = c.m("compressor_power", "power it carries from turbine to compressor", "kW", 1e-3); b = outer(sh); M_ = c.mod("core"); Tq = W.x * 1e3 / (w.x * 2 * PI / 60); ri, ro = inner(sh), V("shaft outside radius at its thinner part", 38.0 if False else sorted(sh["radii"]["own"])[len(sh["radii"]["own"]) // 2], "mm", MS); J = PI / 2 * ((ro.x * 1e-3) ** 4 - (ri.x * 1e-3) ** 4)
    return [rec("speed", "Turning speed", w.x, "rpm", "speed = chosen blade tip speed / (2 pi x tip radius)", [w], "gtt"), rec("load", "Twist it carries", Tq, "N m", "torque = power / (2 pi x turns per second)", [W, w], "shigley"), rec("load", "Shear in the shaft from that twist", Tq * ro.x * 1e-3 / J / 1e6, "MPa", "stress = torque x ro / (pi/2 (ro^4 - ri^4))", [W, w, ro, ri], "shigley")]
@rule(r"^core_\w*bearing_inner")
def _(p, sh, parts, c): return [dn(rpm(c), V("bore", 2 * inner(sh).x, "mm", MS)), rim(rpm(c), outer(sh)), no("load", "Load on the bearing", "The end push of compressor and turbine depends on the pressure on every face of the rotor; that was not worked out, so no life can be given.")]
@rule(r"^core_\w*bearing_(cage|roll|ball)")
def _(p, sh, parts, c):
    n = re.search(r"core_(\w+)_bearing", p["id"]).group(1); D = 2 * float(np.hypot(*centre(p)[1:])) if "cage" not in p["id"] else 2 * (outer(sh).x + inner(sh).x) / 2; d = V("roller diameter", sorted(sh["size"])[0], "mm", MS) if "cage" not in p["id"] else V("ring width in the radius, taken as the roller diameter", outer(sh).x - inner(sh).x, "mm", MS); return [cage(rpm(c), d, V("pitch diameter", D, "mm", MS))]
@rule(r"^core_\w*bearing_outer|^core_bearing_clamp")
def _(p, sh, parts, c): return [no("load", "Load on the bearing", "It stands still and passes the rotor's side and end loads to the casing. Those depend on balance quality and on the pressure on every rotor face, which were not worked out.")]
@rule(r"^core_(vanes|vane|tip_ring)_?")
def _(p, sh, parts, c): i = int(re.search(r"_(\d+)", p["id0"]).group(1)); j = min(max(i - (1 if "tip" in p["id"] else 0), 0), 5); return [air_T(c, j / 5), rim(rpm(c), V("blade tip radius beside it", c.mod("core").tip(c.mod("core").XS[j]), "mm", "src/core.py: tip()"), "speed") | dict(label="Speed of the blade tips running past it")] + ([] if "tip" in p["id"] else [no("load", "Air load on the vanes", "The push of the air depends on the exact turning in each row, which was not calculated; blade shapes here are drawn, not designed for flow.")])
@rule(r"^core_case_(upper|lower)|^core_collector")
def _(p, sh, parts, c): M = c.mod("core"); return [P_(c, "AIR_OUT_0", label="Largest air pressure inside"), T_(c, "AIR_OUT_0", label="Air temperature at its hot end"), hoop(c.p("AIR_OUT_0"), V("bore radius", M.BORE[-1] if "case" in p["id"] else 205.0 * 0 + bore(sh).x, "mm", "src/core.py: BORE" if "case" in p["id"] else MS), wall(sh, .25), p["material"])]
@rule(r"^core_(front_frame|nose|front_cover|inlet_seal|inlet_bolt|unison)")
def _(p, sh, parts, c): return ([bolted(c, p, sh, parts, "CORE_AIR_IN")] if "bolt" in p["id"] else [P_(c, "CORE_AIR_IN")]) + [T_(c, "CORE_AIR_IN")]
@rule(r"^core_(air_seal|centre_housing)")
def _(p, sh, parts, c): return [P_(c, "AIR_OUT_0", label="Air pressure on one side"), P_(c, "TURB_HE_IN", label="Helium pressure on the other side"), T_(c, "AIR_OUT_0", label="Air temperature beside it"), rim(rpm(c), V("hole radius", inner(sh).x, "mm", MS)) | dict(label="Speed of the shaft surface turning inside it")]
@rule(r"^core_(gas_seal|rear_seal)")
def _(p, sh, parts, c): return [P_(c, "TURB_HE_IN" if "gas" in p["id"] else "TURB_HE_OUT", label="Helium pressure it holds back"), T_(c, "TURB_HE_IN" if "gas" in p["id"] else "TURB_HE_OUT", label="Helium temperature beside it"), rim(rpm(c), V("hole radius", inner(sh).x, "mm", MS)) | dict(label="Speed of the shaft surface turning inside it")]
@rule(r"^core_(inlet_volute|turb_)")
def _(p, sh, parts, c): o = [P_(c, "TURB_HE_IN"), T_(c, "TURB_HE_IN")]; return o + ([hoop(c.p("TURB_HE_IN"), bore(sh, 4), wall(sh), p["material"])] if re.search("volute|case", p["id"]) else [])
@rule(r"^core_(exhaust_volute|end_plate|end_bolt)")
def _(p, sh, parts, c): o = [P_(c, "TURB_HE_OUT"), T_(c, "TURB_HE_OUT")]; return o + ([hoop(c.p("TURB_HE_OUT"), bore(sh, 4), wall(sh), p["material"])] if "volute" in p["id"] else [bolted(c, p, sh, parts, "TURB_HE_OUT")] if "bolt" in p["id"] else [endload(c.p("TURB_HE_OUT"), V("radius the pressure acts on", outer(sh).x * .8, "mm", "0.8 x outside radius, inside its bolts (" + MS + ")"))])
@rule(r"^core_tie_(rod|nut)")
def _(p, sh, parts, c): return [no("load", "Squeeze in the rod", "It must be tighter than any force that tries to open the disc stack. That depends on the blade loads and bending of the rotor, which were not worked out."), rim(rpm(c), V("distance from the axis", float(np.hypot(*centre(p)[1:])), "mm", MS)) | dict(label="Speed at which it is carried round")]
@rule(r"^core_split_(bolt|nut)")
def _(p, sh, parts, c): M = c.mod("core"); n = V("bolts along both splits", len(parts), "", "counted"); P = c.p("AIR_OUT_0"); A = V("mean bore radius", np.mean(M.BORE), "mm", "src/core.py: BORE"); H = V("length of the split", M.X1 - M.X0, "mm", "src/core.py: X0, X1"); return [rec("load", "Pull on each bolt from the air pressure", P.x * 1e5 * 2 * A.x * H.x * 1e-6 / n.x / 1e3, "kN", "force per bolt = p x bore x length / number of bolts", [P, A, H, n], "shigley", "High on purpose: it uses the pressure at the hot end for the whole length."), T_(c, "AIR_OUT_0", label="Air temperature at the hot end")]
# ---- pumps
def pump_of(p): return "H2" if re.search(r"^pumps_h", p["id"]) else "LOX" if re.search(r"^pumps_(o|l)", p["id"]) else "CIRC"
def pump_rpm(p, c, parts=None):
    k = pump_of(p)
    if k == "H2": return rpm(c, "hydrogen_pump")
    for q in ("oxygen_pump",) if k == "LOX" else ("circulator", "helium_circulator"):
        if q in c.R: return rpm(c, q)
    if k == "LOX":
        q = [(a, b) for a, b in zip(c.items, c.shapes) if re.match(r"pumps_lox_(main_)?impeller", a["id"])]
        if q: u = c.m("oxygen_wheel_tip_speed", "wheel edge speed needed for the pressure rise", "m/s"); r = max(outer(b).x for a, b in q); return V("shaft speed", u.x / (r * 1e-3) * 30 / PI, "rpm", f"src/calcs.py: oxygen_wheel_tip_speed, over the measured wheel radius of {r:.1f} mm")
    raise Need("src/calcs.py gives no shaft speed for this machine, so nothing that depends on speed can be calculated")
def inlet(k): return {"H2": "H2_PUMP_IN", "LOX": "LOX_PUMP_IN", "CIRC": "CIRC_IN"}[k]
def outlet(k): return {"H2": "H2_PUMP_OUT", "LOX": "LOX_PUMP_OUT", "CIRC": "CIRC_OUT"}[k]
def tin(k): return {"H2": "H2_TURB_IN", "LOX": "LOX_TURB_IN"}.get(k, "CIRC_OUT")
def tout(k): return {"H2": "H2_TURB_OUT", "LOX": "LOX_TURB_OUT"}.get(k, "CIRC_OUT")
@rule(r"^pumps_\w*(wheel|impeller|inducer|wheel_spacer|piston|shaft_nut|front_nut|rear_nut|_spacer|runner|magnet|rotor)")
def _(p, sh, parts, c): k = pump_of(p); w = pump_rpm(p, c); hot = re.search("wheel|shaft_nut_rear", p["id"]); s = tin(k) if hot else outlet(k); return [rec("speed", "Turning speed", w.x, "rpm", "speed = wheel edge speed needed for the pressure rise / (2 pi x wheel radius)", [w], "gtt"), rim(w, outer(sh)), disc(w, inner(sh), outer(sh), dens(p), p["material"]), T_(c, s, label="Temperature of the " + ("hot hydrogen that drives it" if hot and k != "CIRC" else "fluid around it"))]
@rule(r"^pumps_\w*shaft$")
def _(p, sh, parts, c):
    k = pump_of(p); w = pump_rpm(p, c); W = c.m({"H2": "hydrogen_pump_power", "LOX": "oxygen_pump_power", "CIRC": "circulator_power"}[k], "power it carries", "kW", 1e-3); return [rec("speed", "Turning speed", w.x, "rpm", "speed = wheel edge speed needed for the pressure rise / (2 pi x wheel radius)", [w], "gtt"), rec("load", "Twist it carries", W.x * 1e3 / (w.x * 2 * PI / 60), "N m", "torque = power / (2 pi x turns per second)", [W, w], "shigley"), T_(c, outlet(k), low=True, label="Temperature at its cold end"), T_(c, tin(k), label="Temperature at its hot end")]
@rule(r"^pumps_\w*wear")
def _(p, sh, parts, c): k = pump_of(p); return [P_(c, outlet(k), label="Largest pressure beside it"), T_(c, outlet(k), low=True, label="Temperature around it"), rim(pump_rpm(p, c), V("hole radius", inner(sh).x, "mm", MS)) | dict(label="Speed of the wheel surface turning inside it")]
@rule(r"^pumps_\w*(brg|bearing)_(inner)")
def _(p, sh, parts, c): w = pump_rpm(p, c); return [dn(w, V("bore", 2 * inner(sh).x, "mm", MS)), rim(w, outer(sh)), T_(c, outlet(pump_of(p)), low=True, label="Temperature of the liquid that cools it" if pump_of(p) != "CIRC" else "Temperature of the gas around it")]
@rule(r"^pumps_\w*(brg|bearing)_(cage|ball|roll)")
def _(p, sh, parts, c): w = pump_rpm(p, c); ball = "cage" not in p["id"]; ax = L.pol(0, L.R_POD, {"H2": L.PODS["H2 pump"], "LOX": L.PODS["Oxygen pump"], "CIRC": L.PODS["Helium circulator"]}[pump_of(p)])[1:]; D = 2 * float(np.hypot(*(centre(p)[1:] - ax))) if ball else outer(sh).x + inner(sh).x; d = V("ball diameter" if ball else "ring width in the radius, taken as the ball diameter", sorted(sh["size"])[0] if ball else outer(sh).x - inner(sh).x, "mm", MS); return [cage(w, d, V("pitch diameter", D, "mm", MS)), T_(c, outlet(pump_of(p)), low=True, label="Temperature around it")]
@rule(r"^pumps_\w*(brg|bearing)_outer|^pumps_\w*race_retainer")
def _(p, sh, parts, c): return [no("load", "Load on the bearing", "Side load depends on balance and on uneven pressure round the pump wheel, which were not worked out."), T_(c, outlet(pump_of(p)), low=True, label="Temperature around it")]
@rule(r"^pumps_\w*(volute|inlet|crossover|return_wall|cover|diffuser|bearing_housing|wear|casing|can|housing)$")
def _(p, sh, parts, c):
    k = pump_of(p); hot = "turbine" in p["id"] or "rear_cover" in p["id"]; s = tin(k) if hot else inlet(k) if re.search("_inlet$|_cover$", p["id"]) else outlet(k); o = [P_(c, s), T_(c, s, low=not hot)]
    return o + ([hoop(c.p(s), bore(sh, 4), wall(sh), p["material"])] if re.search("volute|_inlet|casing|housing|can", p["id"]) else [endload(c.p(s), V("radius the pressure acts on", outer(sh).x * .8, "mm", "0.8 x outside radius (" + MS + ")"))] if "cover" in p["id"] else [])
@rule(r"^pumps_\w*(nozzle|stator|tip_ring|exhaust)")
def _(p, sh, parts, c): k = pump_of(p); s = tout(k) if "exhaust" in p["id"] else tin(k); return [P_(c, s), T_(c, s)] + ([hoop(c.p(s), bore(sh, 4), wall(sh), p["material"])] if "exhaust" in p["id"] else [])
@rule(r"^pumps_\w*(seal|labyrinth)")
def _(p, sh, parts, c): k = pump_of(p); return [P_(c, tin(k), label="Pressure it holds back"), T_(c, tin(k), label="Temperature on its hot side"), rim(pump_rpm(p, c), V("hole radius", inner(sh).x, "mm", MS)) | dict(label="Speed of the shaft surface turning inside it")]
@rule(r"^pumps_\w*joint_\w*bolt")
def _(p, sh, parts, c): k = pump_of(p); hot = re.search("joint_[cd]", p["id"]); s = tin(k) if hot else outlet(k); return [bolted(c, p, sh, parts, s), T_(c, s, low=not hot, label="Temperature of the fluid inside the joint")]
def pod_mass(c, pre):
    J = c.mods.get("_mass")
    if J is None:
        J = {}
        try: J = json.load(open(f"{ROOT}/out/parts.json"))
        except Exception: J = []
        c.mods["_mass"] = J
    m = sum(q["mass_kg"] for q in J if re.search(pre, q["id"]))
    if not m: raise Need("the mass of what it carries is not known yet")
    return V("mass of what hangs on it", m, "kg", "sum of the built parts, out/parts.json")
@rule(r"^(pumps|heat)_\w*(bracket|trunnion|band|clamp|link|padbolt|aframe|strutc|strap)")
def _(p, sh, parts, c): pre = "^" + "_".join(p["id"].split("_")[:2]); m = pod_mass(c, pre); return [weight(c, m, V("places it is held", 4, "", "two at the front, two at the rear"), "Four supports share it equally in this estimate.")]
@rule(r"^pumps_\w*(sensor|plug)")
def _(p, sh, parts, c): k = pump_of(p); hot = re.search("turb", p["id"]); s = tin(k) if hot else outlet(k); return [P_(c, s, label="Largest pressure at its tip"), T_(c, s, low=not hot, label="Temperature at its tip")]
# ---- exchangers and heater
def hx(p): return ("HXA_HE_IN", "HXA_H2_IN", "HXA_H2_OUT") if "hxa" in p["id"] else ("HXB_HE_IN", "HXB_H2_IN", "HXB_H2_OUT")
@rule(r"^heat_hx\w_coil")
def _(p, sh, parts, c): he, h1, h2 = hx(p); r, t = c.g("heat", "RTI", "tube inside radius"), V("tube wall", c.mod("heat").RT - c.mod("heat").RTI, "mm", "src/heat.py: RT, RTI"); k, v, m = c.flow(h1); return [P_(c, h1, label="Hydrogen pressure inside the tubes"), T_(c, h1, low=True, label="Coldest hydrogen inside"), T_(c, he, label="Hottest helium outside"), hoop(c.p(h1), r, t, p["material"]), speed_flow(m, c.rho(k, v), r, c.m("exchanger_tubes_each", "tubes side by side", "")) | dict(note="At the cold inlet, where the hydrogen is densest and slowest.")]
@rule(r"^heat_hx\w_(head|sheet)")
def _(p, sh, parts, c): he, h1, h2 = hx(p); r = c.g("heat", "RSH", "radius the pressure acts on"); return [P_(c, h1, label="Hydrogen pressure on its outer side"), P_(c, he, label="Helium pressure on its inner side" if "sheet" in p["id"] else "Helium pressure beyond the tube plate"), T_(c, h1, h2, low=True, label="Coldest hydrogen beside it"), T_(c, h2, label="Hottest hydrogen beside it"), endload(c.p(h1), r)]
@rule(r"^heat_hx\w_(shell|bellows)")
def _(p, sh, parts, c): he, h1, h2 = hx(p); r = c.g("heat", "RSH", "shell inside radius"); return [P_(c, he, label="Helium pressure inside"), T_(c, he), hoop(c.p(he), r, V("shell wall", c.mod("heat").TSH, "mm", "src/heat.py: TSH") if "shell" in p["id"] else wall(sh), p["material"])]
@rule(r"^heat_hx\w_(core|sleeve|seal)")
def _(p, sh, parts, c): he, h1, h2 = hx(p); return [P_(c, he, label="Helium pressure around it (the same on both sides)"), T_(c, he)]
@rule(r"^heat_htr\w*(liner|burn|inject|face|post|dome|spark|ign)")
def _(p, sh, parts, c): return [P_(c, "HTR_GAS_OUT", label="Gas pressure in the burner"), T_(c, "HTR_GAS_OUT", label="Temperature of the gas once it is mixed", note="The flame itself is hotter before it is mixed; that peak is not calculated."), T_(c, "HTR_LOX_IN", low=True, label="Coldest oxygen beside it")]
@rule(r"^heat_htr\w*(gas_|cone|outlet|mix)")
def _(p, sh, parts, c): return [P_(c, "HTR_GAS_OUT"), T_(c, "HTR_GAS_OUT")]
@rule(r"^heat_htr_(h_|lox)")
def _(p, sh, parts, c): s = "HTR_LOX_IN" if "lox" in p["id"] else "HTR_H2_IN"; return [P_(c, s), T_(c, s)]
@rule(r"^heat_htr\w*(blade|core|sheet|plate)")
def _(p, sh, parts, c): return [P_(c, "HTR_HE_IN", label="Helium pressure on one side"), P_(c, "HTR_GAS_OUT", label="Burnt gas pressure on the other side"), T_(c, "HTR_HE_OUT", label="Hottest helium beside it"), rec("heat", "Heat passed to the helium each second", c.m("heater_heat_air_mode", "").x / 1e6, "MW", "heat = helium flow x heat capacity x temperature rise", [c.T("HTR_HE_IN"), c.T("HTR_HE_OUT")], "Engine balance of this project, src/calcs.py (formulas and sources listed there)")]
@rule(r"^heat_htr")
def _(p, sh, parts, c): o = [P_(c, "HTR_HE_IN"), T_(c, "HTR_HE_OUT")]; return o + ([hoop(c.p("HTR_HE_IN"), c.g("heat", "RHS", "shell inside radius"), V("shell wall", c.mod("heat").RHO - c.mod("heat").RHS, "mm", "src/heat.py: RHO, RHS"), p["material"])] if "shell" in p["id"] else [])
@rule(r"^heat_\w*(tap|sensor|plug)")
def _(p, sh, parts, c): he = hx(p)[0]; return [P_(c, he, hx(p)[1], label="Largest pressure at its tip"), T_(c, he, label="Largest temperature at its tip")]
@rule(r"^heat_")
def _(p, sh, parts, c): he = hx(p)[0]; return [P_(c, he), T_(c, he)]
# ---- rocket chambers
def gas(c):
    """Combustion gas properties worked back from the results of src/calcs.py: no new inputs."""
    pc, pe, M, cs, T = c.m("pc", "", "Pa"), c.m("bell_exit_pressure", ""), c.m("bell_exit_mach", ""), c.m("rocket_characteristic_velocity", "characteristic speed c*", "m/s"), c.m("rocket_chamber_temperature", "burnt gas temperature", "K"); lo, hi = 1.02, 1.6
    for _ in range(60): g = (lo + hi) / 2; r = (1 + (g - 1) / 2 * M.x ** 2) ** (g / (g - 1)); lo, hi = (g, hi) if r > pc.x / pe.x else (lo, g)
    if not 1.05 < g < 1.45: g = 1.2
    G = math.sqrt(g) * (2 / (g + 1)) ** ((g + 1) / 2 / (g - 1)); R_ = (cs.x * G) ** 2 / T.x; W = 8314.46 / R_; cp = g * R_ / (g - 1); mu = 1.184e-7 * W ** .5 * T.x ** .6; fr = "worked back from c*, exit pressure and exit Mach number in src/calcs.py"
    return V("chamber pressure", pc.x / 1e5, "bar", "src/calcs.py: pc"), cs, T, V("heat capacity of the gas", cp, "J/kg K", fr), V("viscosity of the gas", mu, "Pa s", "mu = 1.184e-7 x sqrt(molar mass) x T^0.6 (Bartz's own estimate)"), V("Prandtl number", 4 * g / (9 * g - 5), "", "4g/(9g - 5)"), V("heat capacity ratio", g, "", fr)
def ch_heat(c, r_mm, M, Tw, label, where):
    pc, cs, T, cp, mu, pr, g = gas(c); rt = V("throat diameter", 2 * L.CH_RT, "mm", "src/layout.py: CH_RT"); return bartz(pc, cs, rt, V("diameter " + where, 2 * r_mm, "mm", "src/layout.py"), T, Tw, cp, mu, pr, g, V("curve radius of the throat", 1.0 * 2 * L.CH_RT, "mm", "taken as one throat diameter"), V("Mach number there", M, "", "1 at the throat, by definition of a throat" if M == 1 else "small in the chamber"), label)
@rule(r"^chambers_liner|^chambers_coldring|^chambers_throat")
def _(p, sh, parts, c):
    M = c.mod("chambers"); k = V("heat conduction of the copper", PROPS["Copper alloy (GRCop-42)"][2], "W/m K", HB); t = c.g("chambers", "HOTWALL", "copper between gas and hydrogen"); Tc = c.T("COOL_RING_IN"); ks, vs, m = c.flow("COOL_RING_IN"); n = V("cooling channels", M.N_CHAN, "", "src/chambers.py: N_CHAN"); w = V("channel width at the throat", float(M.chan_w(L.L_THROAT)), "mm", "src/chambers.py: chan_w at the throat"); h = c.g("chambers", "CH_DEPTH", "channel depth"); A = w.x * h.x * 1e-6; Dh = 2 * w.x * h.x / (w.x + h.x) * 1e-3; G_ = m.x / 12 / n.x / A
    if not (c.C and getattr(c.C, "HAVE", False)): raise Need("the cooling side needs the CoolProp fluid tables, which are not here")
    q = lambda s: c.C.CP(s, "T", vs["T_K"], "P", vs["p_Pa"], "Hydrogen"); Re = G_ * Dh / q("V"); Pr = q("V") * q("C") / q("L"); hc = V("heat passed by the hydrogen film", .023 * Re ** .8 * Pr ** .4 * q("L") / Dh, "W/m2 K", "Dittus-Boelter: 0.023 Re^0.8 Pr^0.4 k/Dh, channels of 1/12 of the cooling flow"); Tw = 900.0
    for _ in range(40): hg, Taw, _r = ch_heat(c, L.CH_RT, 1, V("", Tw, "K", ""), "", ""); qf = (Taw - Tc.x) / (1 / hg + t.x * 1e-3 / k.x + 1 / hc.x); Tw = .5 * Tw + .5 * (Taw - qf / hg)
    r = ch_heat(c, L.CH_RT, 1, V("wall temperature (found together with the heat flow)", Tw, "K", "solved so that both sides carry the same heat"), "Heat flowing into the wall at the throat", "at the throat")[2]; tw = rec("temperature", "Hottest copper, at the throat", Tw, "K", "q = (Taw - Tc) / (1/hg + t/k + 1/hc);  Tw = Taw - q/hg", [V("gas temperature felt by the wall", Taw, "K", "T x recovery"), Tc, V("heat passed by the gas film", hg, "W/m2 K", "Bartz"), hc, t, k, n, w, h], "lienhard", f"Copper alloy of this kind is usually kept below about {PROPS['Copper alloy (GRCop-42)'][4]} K ({HB})." + (" This estimate is ABOVE that: the cooling as drawn is not enough on paper." if Tw > PROPS['Copper alloy (GRCop-42)'][4] else "") + " Rib cooling, soot and hot streaks are ignored.", limit=PROPS['Copper alloy (GRCop-42)'][4])
    return [P_(c, "chambers", label="Gas pressure in the chamber"), T_(c, "chambers", label="Temperature of the burning gas", note="Far above the melting point of copper: only the cooling keeps the wall solid."), r, tw]
@rule(r"^chambers_jacket")
def _(p, sh, parts, c): M = c.mod("chambers"); return [P_(c, "COOL_RING_IN", label="Hydrogen pressure in the channels under it"), T_(c, "COOL_RING_IN"), hoop(c.p("COOL_RING_IN"), V("inside radius", L.CH_RI + M.HOTWALL + M.CH_DEPTH, "mm", "src/layout.py: CH_RI; src/chambers.py: HOTWALL, CH_DEPTH"), c.g("chambers", "JK", "jacket wall"), p["material"])]
@rule(r"^chambers_(face|posts|dist|dome|body|igtube|igniter|gasket|damper)")
def _(p, sh, parts, c):
    k = p["id"].split("_")[1]; o = [P_(c, "chambers", label="Gas pressure in the chamber")]
    if k in ("face", "body", "gasket", "damper"): o.append(endload(c.p("chambers"), lay("chamber inside radius", L.CH_RI), "Push of the chamber pressure on it"))
    if k == "posts":
        M = c.mod("chambers"); ks, v, m = c.flow("LOX_RING_IN"); n = V("oxygen posts in the engine", 12 * M.N_ELEM, "", "src/chambers.py: N_ELEM x 12"); o.append(speed_flow(m, c.rho(ks, v), c.g("chambers", "POST_B", "bore radius of a post"), n) | dict(label="Speed of the oxygen in the posts"))
    if k in ("dome", "dist", "posts"): o = [P_(c, "LOX_RING_IN", label="Oxygen pressure"), T_(c, "LOX_RING_IN", low=True, label="Temperature of the oxygen")] + o
    else: o.append(T_(c, "chambers", label="Temperature of the burning gas in front of it", note="The metal is far cooler, because fresh hydrogen flows behind and through it; how much cooler was not calculated."))
    return o
@rule(r"^chambers_(ring|branch)_(lox|air|fuelgas|coolant)")
def _(p, sh, parts, c):
    k = re.search(r"_(lox|air|fuelgas|coolant)", p["id"]).group(1); s = dict(lox="LOX_RING_IN", air="AIR_IN_0", fuelgas="FUEL_RING_IN", coolant="COOL_RING_IN")[k]; R_, x, ro, w = L.RING[k]
    if "ring" in p["id"]:
        o = [P_(c, s), T_(c, s), hoop(c.p(s), lay("bore radius", ro - w), lay("wall", w), p["material"])]
        ks, v, m = c.flow(s); m = V(m.name, m.x * (1 if k == "air" else .5), "kg/s", m.frm + ("" if k == "air" else ", half each way round")); return o + [speed_flow(m, c.rho(ks, v), lay("bore radius", ro - w)) | (dict(note="Taken as the flow from one air pipe.") if k == "air" else {})]
    M = c.mod("chambers"); b, o_ = dict(fuelgas=("FU_B", "FU_O"), lox=("LX_B", "LX_O"), air=("AR_B", "AR_O")).get(k, (None, None)); r = c.g("chambers", b, "bore radius") if b else bore(sh); t = V("wall", getattr(M, o_) - getattr(M, b), "mm", f"src/chambers.py: {o_}, {b}") if b else wall(sh); ks, v, m = c.flow(s); m = V(m.name, m.x / (2 if k == "air" else 12), "kg/s", m.frm + ", share of one branch"); return [P_(c, s), T_(c, s), hoop(c.p(s), r, t, p["material"]), speed_flow(m, c.rho(ks, v), r)]
@rule(r"^chambers_collector")
def _(p, sh, parts, c): return [P_(c, "COOL_RING_IN"), T_(c, "COOL_RING_IN"), hoop(c.p("COOL_RING_IN"), bore(sh, 2), wall(sh), p["material"])]
@rule(r"^chambers_skirt")
def _(p, sh, parts, c): return [P_(c, "bell_exit", label="Gas pressure at the exit"), T_(c, "bell_exit", label="Temperature of the gas at the exit"), ch_heat(c, L.CH_RE, c.m("bell_exit_mach", "").x, V("wall temperature assumed for this estimate", 1100, "K", "assumed, near what the metal can stand"), "Heat flowing into the wall at the exit", "at the exit")[2]]
@rule(r"^chambers_bolt")
def _(p, sh, parts, c): return [separating(c.p("chambers"), lay("radius the pressure acts on (chamber bore)", L.CH_RI), V("bolts in the joint", L.N_CHB, "", "src/layout.py: N_CHB"), V("thread size", L.D_CHB, "mm", "src/layout.py: D_CHB")), thrust_share(c)]
def thrust_share(c, n=12, what="chamber"): F = c.m("vacuum_thrust_bells_only", "thrust of all twelve chambers in vacuum", "kN", 1e-3); return rec("load", f"Thrust of one {what}", F.x / n, "kN", "thrust of all / 12", [F], "sutton", "Counts the twelve bells only, not the gain on the plug.")
@rule(r"^chambers_(band|psensor|tsensor|line|coolclip|bracket)")
def _(p, sh, parts, c): k = p["id"].split("_")[1]; s = "chambers" if k == "psensor" else "COOL_RING_IN"; return ([P_(c, s, label="Pressure it reads")] if "sensor" in k else []) + [T_(c, "COOL_RING_IN", label="Temperature of the hydrogen in the wall beside it"), no("load", "Load", WHYNOT["load"])]
# ---- thrust ring, struts, plug
def strutF(c): return c.m("strut_load", "largest load in one strut", "kN", 1e-3)
@rule(r"^thrust_ring$")
def _(p, sh, parts, c): F = c.m("vacuum_thrust_ideal_plug", "largest possible thrust in vacuum", "kN", 1e-3); return [rec("load", "Thrust it hands on to the struts", F.x, "kN", "thrust = exhaust speed x mass flow + exit pressure x exit area", [F], "sutton", "Upper bound with no losses."), thrust_share(c), no("temperature", "Temperature", WHYNOT["temperature"])]
@rule(r"^thrust_strut_tube")
def _(p, sh, parts, c): ro = outer(sh); r_ = V("inside radius", ro.x - wall(sh).x, "mm", MS); n = V("length between pins", float(np.hypot(L.STRUT1[0] - L.STRUT0[0], L.STRUT0[1] - L.STRUT1[1])), "mm", "src/layout.py: STRUT0, STRUT1"); return [rec("load", "Push along one strut", strutF(c).x, "kN", "force = thrust / 12 / cos(lean of the strut)", [c.m("vacuum_thrust_ideal_plug", "largest possible thrust in vacuum", "kN", 1e-3)], "shigley"), axial(strutF(c), ro, r_), buckle(strutF(c), V("stiffness of the tube", PROPS[p["material"]][0], "GPa", HB + "; depends on how the fibres lie"), ro, r_, n)]
@rule(r"^thrust_strut_\w*pin")
def _(p, sh, parts, c): d = V("pin diameter", max(x for x in (12, 14) if min(abs(np.array(sh["radii"]["own"]) - x / 2)) < .1) if any(min(abs(np.array(sh["radii"]["own"]) - x / 2)) < .1 for x in (12, 14)) else sorted(sh["size"])[1] / 2, "mm", MS); return [shear(strutF(c), d, V("cut planes", 2, "", "held in two ears"))]
@rule(r"^thrust_strut")
def _(p, sh, parts, c): return [rec("load", "Push along the strut that passes through it", strutF(c).x, "kN", "force = thrust / 12 / cos(lean of the strut)", [c.m("vacuum_thrust_ideal_plug", "largest possible thrust in vacuum", "kN", 1e-3)], "shigley")]
@rule(r"^thrust_link")
def _(p, sh, parts, c): return [no("load", "Load", "These links only steady the turbine casing against the plug. The load comes from vibration and heat growth, which were not calculated.")]
def plug_push(c): a, b = c.m("vacuum_thrust_ideal_plug", "thrust with a perfect plug", "kN", 1e-3), c.m("vacuum_thrust_bells_only", "thrust of the bells alone", "kN", 1e-3); return rec("load", "Largest push of the gas on the plug", a.x - b.x, "kN", "push = thrust with a perfect plug - thrust of the bells alone", [a, b], "Engine balance of this project, src/calcs.py (formulas and sources listed there)", "Upper bound: as drawn, the jets are not tilted enough to get all of it.")
@rule(r"^thrust_plug_(wall|jacket|manifold|distributor|leg|dish|base)")
def _(p, sh, parts, c):
    k = p["id"].split("_")[2]; o = [P_(c, "PLUG_H2_IN", label="Hydrogen pressure"), T_(c, "PLUG_H2_IN", label="Temperature of the hydrogen that arrives")]
    if k == "wall": o += [T_(c, "bell_exit", label="Temperature of the gas that sweeps over it", note="Gas temperature at the bell exits; where it is slowed at the wall it is hotter still."), plug_push(c), no("temperature", "Temperature of the copper", "It depends on where each jet lands and how it spreads, which needs a flow simulation; none was made. The colours in the picture are drawn, not calculated.")]
    elif k in ("distributor", "leg", "manifold"): o += [hoop(c.p("PLUG_H2_IN"), bore(sh, 1.5), wall(sh), p["material"])]
    else: o += [plug_push(c)] if k == "jacket" else []
    return o + ([] if k == "wall" else [no("flow", "Flow", "How much of the cooling hydrogen goes to the plug is not fixed in the engine balance.")])
@rule(r"^thrust_plug_bolt|^thrust_plug_screws")
def _(p, sh, parts, c): f = plug_push(c); return [f, no("load", "Pull on each bolt", "The gas pushes the plug onto its seat, so the bolts only hold it in place; what pulls on them is vibration, which is not defined here.")]
@rule(r"^thrust_plug")
def _(p, sh, parts, c): return [plug_push(c), no("temperature", "Temperature", WHYNOT["temperature"])]
# ---- inlet
def glow(c, pe, Me, x, label="Temperature the skin settles at when it glows its heat away"):
    """Turbulent flat plate (reference temperature method) against radiation from one side."""
    T0 = c.m("ambient_temperature", "outside air temperature", "K"); M = c.m("mach", "flight Mach number", ""); Te = T0.x * (1 + .2 * M.x ** 2) / (1 + .2 * Me.x ** 2); ue = Me.x * math.sqrt(1.4 * 287.05 * Te); Taw = Te * (1 + .89 * .2 * Me.x ** 2); Tw = 700.0; em = V("how well it glows (emissivity)", .8, "", "typical for oxidised metal, assumed")
    for _ in range(200): Ts = .5 * (Tw + Te) + .22 * (Taw - Te); rho = pe.x * 1e5 / 287.05 / Ts; mu = 1.458e-6 * Ts ** 1.5 / (Ts + 110.4); h = rho * ue * 1005 * .0296 * (rho * ue * x.x * 1e-3 / mu) ** -.2 * .71 ** (-2 / 3); Tw = .9 * Tw + .1 * (max(0, h * (Taw - Tw)) / em.x / 5.67e-8) ** .25
    return rec("temperature", label, Tw, "K", "h (Taw - Tw) = e s Tw^4;  h = 0.0296 Re*^-0.2 Pr^-2/3 x density* x speed x cp, air values at T* = (Tw + Te)/2 + 0.22 (Taw - Te)", [T0, M, pe, Me, x, em], "lienhard", "One side only, no heat flowing inwards; good to perhaps 10 percent of the temperature.")
def cone_p(c):
    M, T, p, Ms, b = c.m("mach", "flight Mach number", ""), c.m("ambient_temperature", "outside air temperature", "K"), c.m("ambient_pressure", "outside air pressure", "bar", 1e-5), c.m("cone_surface_mach", "Mach number at the cone surface", ""), c.m("cone_shock_angle", "shock angle", "deg"); Mn = M.x * math.sin(math.radians(b.x)); r = ((2.4 * Mn ** 2) / (.4 * Mn ** 2 + 2)) ** 3.5 * (2.4 / (2.8 * Mn ** 2 - .4)) ** 2.5; ps = p.x * (1 + .2 * M.x ** 2) ** 3.5 * r / (1 + .2 * Ms.x ** 2) ** 3.5
    return V("air pressure on the cone", ps, "bar", "from the two Mach numbers below"), [M, p, Ms, b]
def skin_T(c): M, T = c.m("mach", "flight Mach number", ""), c.m("ambient_temperature", "outside air temperature", "K"); return rec("temperature", "Temperature the skin would reach if nothing cooled it", T.x * (1 + .89 * .2 * M.x ** 2), "K", "T = T outside x (1 + 0.89 x 0.2 M^2)", [T, M], "naca", "0.89 is the usual recovery factor for a turbulent skin of air. Heat radiated away lowers it.")
@rule(r"^intake_spike_tip|^intake_cowl_lip")
def _(p, sh, parts, c):
    M, T, a = c.m("mach", "flight Mach number", ""), c.m("ambient_temperature", "outside air temperature", "K"), c.m("ambient_pressure", "outside air pressure", "bar", 1e-5); return [rec("temperature", "Temperature of the air brought to rest at the edge", c.m("stagnation_temperature", "").x, "K", "heat content after = heat content before + speed^2 / 2, with real-gas air", [T, c.m("flight_speed", "flight speed", "m/s")], "naca"), rec("pressure", "Air pressure at the very front", a.x * (1.2 * M.x ** 2) ** 3.5 * (2.4 / (2.8 * M.x ** 2 - .4)) ** 2.5, "bar", "p2 = p (1.2 M^2)^3.5 x (2.4 / (2.8 M^2 - 0.4))^2.5", [a, M], "naca", "Rayleigh's formula for a blunt point behind a normal shock, for air."), no("heat", "Heat flow into the edge", "It depends on the sharpness of the edge after wear; the tip radius is a drawing choice, so no value is claimed.")]
@rule(r"^intake_spike_(cone|shoulder|frame|aft)")
def _(p, sh, parts, c): q, I = cone_p(c); r = lay("radius of the base of the spike", c.mod("intake").R_SH if c.mod("intake") and hasattr(c.mod("intake"), "R_SH") else L.R_LIP); r.frm = "src/intake.py: R_SH"; return [rec("pressure", "Air pressure on the cone", q.x, "bar", "p = p outside x (1 + 0.2 M^2)^3.5 x shock loss / (1 + 0.2 Mcone^2)^3.5", I, "naca", "Shock loss from the normal-shock formula at M sin(shock angle)."), rec("load", "Push of the air on the whole spike", q.x * 1e5 * PI * (r.x * 1e-3) ** 2 / 1e3, "kN", "force = p x pi r^2", [q, r], "shigley", "The cone pressure is taken over the whole base; pressure behind it is not subtracted."), skin_T(c)] + ([glow(c, q, I[2], V("distance from the tip", max(30.0, .5 * (p["bbox"][0] + p["bbox"][3])), "mm", MS))] if "cone" in p["id"] else [])
@rule(r"^intake_(ball_nut|drive_screw|push_tube|drive_locknut|screw_housing|screw_bearing|centre_tube)")
def _(p, sh, parts, c): q, I = cone_p(c); r = c.g("intake", "R_SH", "radius of the base of the spike"); return [rec("load", "Largest push it has to hold", q.x * 1e5 * PI * (r.x * 1e-3) ** 2 / 1e3, "kN", "force = p x pi r^2", [q, r], "shigley", "The cone pressure is taken over the whole base; pressure behind it is not subtracted, so this is high."), no("speed", "Speed", "How fast the spike must move is not defined in this concept.")]
@rule(r"^intake_(motor)")
def _(p, sh, parts, c): return [no("load", "Torque", "It depends on how fast the spike must move and on the friction of the screw, which are not defined here.")]
@rule(r"^intake_(cowl_frame|fairing|service|louvre|door|strut_bolt|harness|pressure|seal_retainer)")
def _(p, sh, parts, c): return [T_(c, "plenum", label="Hottest air that can reach it through the bleed openings", note="It is not in the main air stream. How hot it really gets depends on how much air is bled off, which is not calculated."), no("load", "Load", WHYNOT["load"])]
@rule(r"^intake_(hub|strut|cowl_inner|spike_sleeve|spike_seal|seal|bleed|sensor_rake)")
def _(p, sh, parts, c): o = [P_(c, "plenum", label="Air pressure at the end of the inlet"), T_(c, "plenum", label="Temperature of the air inside", note="The air has given up its speed here, so it is as hot as it ever gets. The wall comes close to this unless something cools it.")]; return o + ([hoop(c.p("plenum"), lay("bore radius at the rear", L.RA_OUT), V("skin thickness", c.mod("intake").SK, "mm", "src/intake.py: SK"), p["material"])] if "cowl_inner" in p["id"] and hasattr(c.mod("intake"), "SK") else [])
@rule(r"^intake_cowl_(panel|rail)|^intake_cowl")
def _(p, sh, parts, c): return [skin_T(c), c_dyn(c)] + ([glow(c, c.m("ambient_pressure", "outside air pressure", "bar", 1e-5), c.m("mach", "Mach number along the panel", ""), V("distance from the lip", max(30.0, .5 * (p["bbox"][0] + p["bbox"][3]) - L.X_LIP), "mm", MS))] if "panel" in p["id"] else [])
def c_dyn(c): q = c.m("dynamic_pressure", "", "bar", 1e-5); return rec("pressure", "Push of the outside air stream (dynamic pressure)", q.x, "bar", "q = density x speed^2 / 2", [c.m("flight_speed", "flight speed", "m/s"), c.m("ambient_pressure", "outside air pressure", "bar", 1e-5)], "naca", "A panel that lies along the stream feels only a small part of it.")
@rule(r"^intake_(tip|coolant)")
def _(p, sh, parts, c): return [skin_T(c), no("flow", "Coolant flow", "The small coolant flow to the tip is not part of the engine balance."), no("pressure", "Coolant pressure", "Not fixed in the engine balance.")]
@rule(r"^intake_")
def _(p, sh, parts, c): return [T_(c, "plenum", label="Hottest air beside it"), no("load", "Load", WHYNOT["load"])]
# ---- bypass burners
@rule(r"^byp_(neck|bellows|flange|seal)$|^byp_(neck|bellows|flange|seal)_")
def _(p, sh, parts, c): q = L.P["BYP_0"]; k = p["id"].split("_")[1]; r = c.g("bypass", "RI", "duct inside radius"); return pipe_set(c, p, sh, "BYP_0", r=r, t=wall(sh))[:4] if k in ("neck", "bellows") else [P_(c, "BYP_0"), T_(c, "BYP_0"), endload(c.p("BYP_0"), r, "Force trying to push the joint open")]
@rule(r"^byp_(casing|nozzle|joint_clamp)")
def _(p, sh, parts, c): o = [P_(c, "BYP_0"), T_(c, "BYP_0", label="Temperature of the air before it is burned", note="The flame is hotter. No burner temperature was calculated, because the fuel share of the bypass is not fixed.")]; r = V("inside radius", 84.0 if False else outer(sh).x - wall(sh).x, "mm", MS); return o + ([hoop(c.p("BYP_0"), r, wall(sh), p["material"])] if "casing" in p["id"] or "nozzle" in p["id"] else [endload(c.p("BYP_0"), c.g("bypass", "RI", "duct inside radius"), "Force trying to pull the joint apart")])
@rule(r"^byp_(fuel_ring|spray_bars)")
def _(p, sh, parts, c): return [P_(c, "BYPFUEL_0", label="Largest pressure of the hydrogen that feeds it"), T_(c, "BYPFUEL_0", label="Temperature of the hydrogen inside"), no("flow", "Flow", "The fuel share of the bypass burners is not fixed in the engine balance.")]
@rule(r"^byp_(flame_holder|liner|igniter|flame_sensor)")
def _(p, sh, parts, c): return [P_(c, "BYP_0", label="Air pressure around it"), T_(c, "BYP_0", label="Temperature of the air before it is burned", note="The flame is hotter. No burner temperature was calculated, because the fuel share of the bypass is not fixed.")]
@rule(r"^byp_bolt")
def _(p, sh, parts, c): q = L.P["BYP_0"]; f = "src/layout.py: BYP_0"; return [separating(c.p("BYP_0"), V("radius the pressure acts on (pipe outside)", q["ro"], "mm", f), V("bolts in the joint", q["fl"][2], "", f), V("thread size", q["fl"][3], "mm", f)), T_(c, "BYP_0", label="Temperature of the air inside the joint")]
@rule(r"^byp_support")
def _(p, sh, parts, c): m = pod_mass(c, "^byp_(casing|liner|nozzle|flame_holder|spray_bars|fuel_ring)"); m = V("mass of one burner", m.x / 6, "kg", m.frm + ", one of six"); return [weight(c, m, V("places it is held", 2, "", "this bracket and the duct joint"), "Shared between this bracket and the duct.")]
@rule(r"^byp_\w*(blanket|harness)")
def _(p, sh, parts, c): return [T_(c, "BYP_0", label="Temperature of the air in the duct under it"), no("temperature", "Temperature on its outside", "It depends on how many foil layers there are and how tightly they are packed, which is not defined.")]
@rule(r"^small_")
def _(p, sh, parts, c): return []
