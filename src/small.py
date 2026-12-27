"""Module small: controllers, wiring looms, helium and sensing tubes, clips and sensors.
Nothing here has a typed-in route. World() reads the built neighbours from out/_cache, makes a distance grid of all of them, and the looms are routed through the free space between ports, plugs and pads that are looked up by name in the neighbours.
Clips stand on real flat spots of the neighbours (Spots) or grip the thrust struts, and the cables are drawn through the clips afterwards."""
import os, re, sys, json, time, hashlib
import numpy as np
from cad import *
from cad import _ck
import layout as L
from common import Part, ROOT
G = "Sensors, wiring and control"
SS, TI, ALI, ANO, FAST, CAB, GLASS, POLY, BRZ, CU, CFRP, PTFE, IN718 = ("Stainless steel 321", "Titanium 6Al-4V", "Aluminium-lithium 2195", "Aluminium 6061 (anodised)", "Steel A286 (fasteners)", "Cable (silicone jacket)", "Glass-fibre sleeve", "Polyimide (orange)", "Bronze",
    "Copper alloy (GRCop-42)", "Carbon fibre composite", "PTFE", "Nickel alloy (Inconel 718)")
D = os.path.dirname(os.path.abspath(__file__)); ENG = os.path.dirname(D); SCR = f"{ROOT}/run/scratch/small"
CY = aim((0, 0, 0), (0, 1, 0), (1, 0, 0))            # local +X -> engine +Y (outwards at t=0)
def out(m, x, r, z=0.0, roll=0.0): return put(m, shift(x, r, z) @ CY @ rx(roll))          # a thing built along +X, standing outwards at t=0

# ================================================================== boxes on the casing bars. Local frame: x along the engine, y outwards (true radius), z sideways
R_RAIL, Z_RAIL = 562.0, 17.0                          # top and offset of the two rails on every casing bar (module cooler)
X_BAY = {"front": 1888.0, "rear": 2222.0}             # middle of the bar between the flanges and the round pads
Y_TRAY, T_TRAY, H_MNT = 572.0, 4.0, 9.0               # mounting tray: underside, thickness; rubber mount height
Y_BOX = Y_TRAY + T_TRAY + H_MNT
BOX_L, BOX_W, BOX_H, LID_H, WALL = 192.0, 92.0, 46.0, 13.0, 3.5
EAR = (BOX_L / 2 + 8.0, 38.0)                         # position of the four mounts
def hexhead(d, h=None): h = h or .65 * d; return U(cyl(1.05 * d, 0, .16 * d, 16), both(prism(ngon(.92 * d, 6), .1 * d, .16 * d + h), rev([(0, 0), (.16 * d + h, 0), (.16 * d + h, .8 * d), (.1 * d + h * .8, .95 * d), (0, .95 * d)], 16)))
def tray(L_=BOX_L, W=BOX_W):
    ex, ez = EAR; y0, y1 = Y_TRAY, Y_TRAY + T_TRAY; m = cbox((-ex - 9, y0, -ez - 8), (ex + 9, y1, ez + 8), 1.0)
    win = [put(prism(rrect(w, h, 7), -1, 9), shift(x, y0 - 2, 0) @ CY) for x, w, h in ((-52, 62, 62), (52, 62, 62))] + [put(prism(rrect(18, 40, 6), -1, 9), shift(0, y0 - 2, 0) @ CY)]
    rib = [cbox((-ex - 8, y0 - 3, s * ez - 2), (ex + 8, y0 + .5, s * ez + 2), .6) for s in (-1, 1)]
    feet = [U(hull([cbox((x - 11, R_RAIL, s * Z_RAIL - 6), (x + 11, R_RAIL + 3, s * Z_RAIL + 6), .6), cbox((x - 7, y0 - .5, s * Z_RAIL - 6), (x + 7, y0 + .5, s * Z_RAIL + 6), .1)]), cbox((x - 9, R_RAIL - 6, s * (Z_RAIL + 3.3) - (0 if s > 0 else 4)), (x + 9, R_RAIL + 2, s * (Z_RAIL + 3.3) + (4 if s > 0 else 0)), .6),
              [put(hexhead(4), aim((x + a, R_RAIL - 2.6, s * (Z_RAIL + 7.2)), (0, 0, s))) for a in (-5, 5)]) for x in (-92, 92) for s in (-1, 1)]
    return cut(U(m, rib, feet), win, [out(cyl(2.5, -T_TRAY - 1, 1, 12), sx * ex, y1, sz * ez) for sx in (-1, 1) for sz in (-1, 1)])
def mount(): return rev([(0, 2.7), (H_MNT, 2.7), (H_MNT, 7), (H_MNT - 1.5, 7), (H_MNT - 2.6, 5.4), (2.6, 5.4), (1.5, 8), (0, 8)], 24)          # rubber mount, waisted
def mount_bolt(): h = H_MNT + 4; return U(cyl(2.5, -h - T_TRAY + .2, .1, 12), hexhead(5))
RCP = 7.0                                             # receptacle barrel radius
def receptacle(r=RCP, L_=12.0):
    s = r + 2.6; return U(cbox((-1, -s, -s), (2.4, s, s), .7), rev([(-1, 0), (L_, 0), (L_, r - 1.4), (L_ - .8, r - .6), (L_ - 4, r - .6), (L_ - 4.4, r), (4.6, r), (4, r - .8), (-1, r - .8)], 24), [put(cyl(1.5, 2, 3.3, 8), shift(0, a * (s - 2), b * (s - 2))) for a in (-1, 1) for b in (-1, 1)])
def dustcap(r=RCP): return rev([(12 - 7, 0), (15.5, 0), (15.5, r - 1), (14.5, r + 1), (9.5, r + 1), (9, r + .3), (7, r + .3), (6.5, r + 1), (5, r + 1)], 24)
def chassis(ports, L_=BOX_L, W=BOX_W, H=BOX_H, caps=()):
    """Open box milled from the solid: floor, walls, four ears with stiffening ribs, screw posts, round plug sockets. ports = [(place 4x4, radius)] with +X out of the wall."""
    ex, ez = EAR; y0 = Y_BOX; b = cbox((-L_ / 2, y0, -W / 2), (L_ / 2, y0 + H, W / 2), 1.6); hol = cbox((-L_ / 2 + WALL, y0 + WALL, -W / 2 + WALL), (L_ / 2 - WALL, y0 + H + 5, W / 2 - WALL), 3)
    post = [out(cyl(5.4, 0, H - 1, 12), sx * (L_ / 2 - 6), y0 + 1, sz * (W / 2 - 6)) for sx in (-1, 1) for sz in (-1, 1)] + [out(cyl(5, 0, H - 1, 12), 0, y0 + 1, sz * (W / 2 - 5)) for sz in (-1, 1)]
    ear = [hull([out(cyl(8, 0, 4, 20), sx * ex, y0, sz * ez), cbox((sx * (L_ / 2 - 2) - 1, y0, sz * ez - 9), (sx * (L_ / 2 - 2) + 1, y0 + 4, sz * ez + 9), .3)]) for sx in (-1, 1) for sz in (-1, 1)]
    rib = [cbox((x - 1.2, y0 + 3, s * W / 2 - 1.4), (x + 1.2, y0 + H - 5, s * W / 2 + 1.4), .5) for x in np.linspace(-L_ / 2 + 14, L_ / 2 - 14, 9) for s in (-1, 1)] if W > 80 else []
    boss = [out(cyl(3.6, 0, 9, 12), x, y0 + WALL - .5, z) for x in (-72, 72) for z in (-30, 30)]
    m = U(cut(b, hol), both(U(post), cbox((-L_ / 2, y0, -W / 2), (L_ / 2, y0 + H, W / 2), 1.5)), ear, rib, boss); m = cut(m, [out(cyl(2.8, -1, 6, 12), sx * ex, y0, sz * ez) for sx in (-1, 1) for sz in (-1, 1)])
    return U(m, [put(receptacle(r), M) for M, r in ports], [put(dustcap(r), M) for M, r in caps])
def lid(L_=BOX_L, W=BOX_W, H=LID_H, nf=11, long=False):
    y = Y_BOX + BOX_H; m = U(cbox((-L_ / 2 - 1.5, y, -W / 2 - 1.5), (L_ / 2 + 1.5, y + 4, W / 2 + 1.5), 1), cbox((-L_ / 2 + 6, y - 2.4, -W / 2 + 12), (L_ / 2 - 6, y + 1, W / 2 - 12), .5))
    if long: fin = [cbox((-L_ / 2 + 16, y + 3, z - .9), (L_ / 2 - 16, y + H, z + .9), .5) for z in np.linspace(-W / 2 + 9, W / 2 - 9, nf)]
    else: fin = [cbox((x - .9, y + 3, -W / 2 + 13), (x + .9, y + H, W / 2 - 13), .5) for x in np.linspace(-L_ / 2 + 26, L_ / 2 - 26, nf) if abs(x) > 17]
    scr = [out(hexhead(4), sx * (L_ / 2 - 6), y + 4, sz * (W / 2 - 6)) for sx in (-1, 1) for sz in (-1, 1)] + [out(hexhead(4), 0, y + 4, sz * (W / 2 - 5)) for sz in (-1, 1)] + ([out(hexhead(4), sx * (L_ / 2 - 6), y + 4, 0) for sx in (-1, 1)] if not long else [])
    return U(m, fin, scr)
def board(k):
    """Circuit board with its components, on four short legs."""
    y = Y_BOX + WALL + 8.5 + 15 * k; r = np.random.default_rng(5 + k); m = [box((-84, y, -36), (84, y + 1.8, 36))]
    for i in range(6):
        for j in range(3): w, d, h = r.uniform(7, 12), r.uniform(6, 9), r.uniform(2.5, 8); x, z = -62 + 25 * i, -22 + 22 * j; m.append(box((x - w, y + 1.5, z - d), (x + w, y + 1.8 + h, z + d))) if (abs(abs(x) - 72) > 17 or j == 1 or k) else None
    m = [q for q in m if q is not None]
    if k: m += [out(cyl(3.6, -13.2, .1, 12), x, y, z) for x in (-72, 72) for z in (-30, 30)]
    return U(m)
def plate(w=34.0, h=17.0): return U(cbox((0, -w / 2, -h / 2), (.9, w / 2, h / 2), .3), [cyl(1.3, .5, 1.6, 8).translate((0, a * (w / 2 - 3), b * (h / 2 - 3))) for a in (-1, 1) for b in (-1, 1)], [cbox((.5, -w / 2 + 7, z - .5), (1.25, w / 2 - 7 - 5 * i, z + .5), .2) for i, z in enumerate((-4, 0, 4))])
def BP(t, bay): return rx(t) @ shift(X_BAY[bay])
def face(sx, y, z): return aim((sx * BOX_L / 2, y, z), (sx, 0, 0))
def side(s, x, y): return aim((x, y, s * BOX_W / 2), (0, 0, s), (0, 1, 0))
Y1, Y2 = Y_BOX + 15.0, Y_BOX + 34.0
SOCK = {"m": (face(1, Y1 + 12, 0), 12.0), "a": (face(1, Y2 - 2, 33), RCP), "b": (face(1, Y2 - 2, -33), RCP)}; [SOCK.__setitem__("cdef"[i], (face(-1, Y2 - 2, z), RCP)) for i, z in enumerate((-33, -11, 11, 33))]; [SOCK.__setitem__("ghij"[i], (side(1, x, Y1 + 10), RCP)) for i, x in enumerate((-60, -30, 30, 60))]

# ------------------------------------------------------------------ helium bottles and valve block
RB_, LB, TB = 27.0, 176.0, 4.0; Y_BOT = 606.0        # bottle outside radius, cylinder length, wall; axis radius
def bottle_wrap():
    a = np.linspace(0, 88, 10) * D2R; h = LB / 2; o = [(-h - 20 * np.sin(q), max(RB_ * np.cos(q), 8.0)) for q in a[::-1]] + [(h + 20 * np.sin(q), max(RB_ * np.cos(q), 8.0)) for q in a]; i = [(x * (1 - .5 / abs(x) if abs(x) > 1 else 1), max(r - TB, 7.0)) for x, r in o]
    o = [(-h - 19, 8.0)] + [p for p in o if p[1] > 8.0] + [(h + 19, 8.0)]; wv = []
    x = np.linspace(-h, h, 23); rr = [RB_ + (.35 if k % 2 else 0) for k in range(23)]; oo = [p for p in o if p[0] < -h] + list(zip(x, rr)) + [p for p in o if p[0] > h]
    ii = [(-h - 19, 7.0)] + [(-h - 15.5 * np.sin(q), (RB_ - TB) * np.cos(q)) for q in np.linspace(68, 0, 6) * D2R] + [(h + 15.5 * np.sin(q), (RB_ - TB) * np.cos(q)) for q in np.linspace(0, 68, 6) * D2R] + [(h + 19, 7.0)]
    return rev([(-h - 19, 8.0)] + [p for p in oo if -h - 19 < p[0] < h + 19] + [(h + 19, 8.0)] + ii[::-1], 48)
def bottle_boss(port):
    h = LB / 2 + 19; b = [(-14, 0), (13, 0), (13, 5), (12, 6), (8, 6), (8, 9.5), (0, 9.5), (0, 7.0), (-14, 7.0)]; m = U(rev(b, 24), prism(ngon(10.5, 6), 1.5, 7)); return cut(m, cyl(2.5, -20, 20, 12) if port else cyl(2.5, -20, 4, 12))
def cradle():
    """Two saddles on one light rail that sits on the casing bar."""
    m = [cbox((-LB / 2 - 4, R_RAIL + 3, -18), (LB / 2 - 8, R_RAIL + 7, 18), .8)]
    for x in (-58, 58): m += [cbox((x - 11, R_RAIL, -23), (x + 11, R_RAIL + 6, 23), 1), hull([cbox((x - 8, R_RAIL + 5, -20), (x + 8, R_RAIL + 7, 20), .5), cbox((x - 8, Y_BOT - 4, -30), (x + 8, Y_BOT - 1, 30), .5)]), [out(hexhead(4), x + a, R_RAIL + 6, z) for a in (0,) for z in (-21.5, 21.5)]]
    m = cut(U(m), move(cyl(RB_ + .35, -200, 200, 48), 0, Y_BOT), [put(prism(rrect(12, 14, 3), -60, 60), shift(x, R_RAIL + 14.5, 0) @ aim((0, 0, 0), (0, 0, 1))) for x in ()], [out(cyl(11, -1, 9, 24), x, R_RAIL) for x in (-88, 2)]); return m
def strap():
    m = U(tube(RB_ + .35 + 1.4, RB_ + .35, -7, 7, 48), [cbox((-7, -1, s * (RB_ + 1) - (0 if s > 0 else 7)), (7, 1.4, s * (RB_ + 1) + (7 if s > 0 else 0)), .3) for s in (-1, 1)]); m = cut(m, box((-10, -60, -60), (10, -.999, 60))); return U(m, [out(hexhead(4), 0, 1.3, s * (RB_ + 5)) for s in (-1, 1)], [out(cyl(1.9, -3.2, 1, 12), 0, 1.3, s * (RB_ + 5)) for s in (-1, 1)])
VX = [-66.0, -22.0, 22.0, 66.0]; Y_BLK, H_BLK = R_RAIL, 23.0        # valve block on the bar: solenoid positions
def valve_block():
    m = U(cbox((-96, Y_BLK, -21), (96, Y_BLK + H_BLK, 21), 1.6), [out(rev([(H_BLK - 1, 0), (H_BLK + 2, 0), (H_BLK + 2, 13), (H_BLK - 1, 14)], 24), x, Y_BLK) for x in VX]); pk = [cbox((x - 9, Y_BLK + 4, s * 21 - 3), (x + 9, Y_BLK + H_BLK - 4, s * 21 + 3), 1) for x in (-44, 0, 44) for s in (-1,)]
    fit = [put(FIT, aim((x, Y_BLK + 13, 21), (0, 0, 1), (0, 1, 0))) for x in VX] + [put(FIT, aim((s * 96, Y_BLK + 13, 0), (s, 0, 0))) for s in (-1, 1)]
    bore = [cyl(2.6, -90, 90, 12).translate((0, Y_BLK + 13, 0))] + [put(cyl(2.0, 0, 60, 12), aim((x, Y_BLK + 13, 6), (0, 0, 1))) for x in VX] + [out(cyl(2.0, 9, 40, 12), x, Y_BLK, z) for x in VX for z in (0, 7)] + [put(cyl(2.0, 0, 60, 12), aim((s * 80, Y_BLK + 13, 0), (s, 0, 0))) for s in (-1, 1)]
    bore = bore[:1] + [put(cyl(2.0, 6, 60, 12), aim((x, Y_BLK + 13, 0), (0, 0, 1))) for x in VX] + bore[5:] + [out(cyl(11, -1, 7.8, 24), x, Y_BLK) for x in (-62, 58)]          # room for the plugged bosses of the bar
    return cut(U(m, fit, [out(hexhead(5), sx * 88, Y_BLK + H_BLK, sz * 14) for sx in (-1, 1) for sz in (-1, 1)]), pk, bore)
FIT = U(prism(ngon(6.2, 6), -1, 5), rev([(4.9, 0), (11, 0), (11, 3.6), (10, 4.4), (4.9, 4.4)], 16)); FIT_X = 11.0       # tube fitting: tube starts on its flat end
def solenoid():
    c = U(rev([(0, 0), (0, 8), (7, 8), (7, 13), (8, 14), (31, 14), (33, 12), (33, 6), (38, 5), (38, 0)], 24), [tube(14.6, 12, 10 + 5 * i, 12.5 + 5 * i, 24) for i in range(4)], prism(ngon(12, 6), 1, 5)); c = cut(c, cyl(4, -1, 6, 12), cyl(2, 5, 12, 12)); return U(c, rev([(-1.9, 1.5), (5.1, 1.5), (5.1, 4), (-1.9, 4)], 12) if False else [], put(receptacle(4.8, 11), aim((22, 0, 13), (0, 0, 1))))

# ================================================================== the neighbours: distance grid, flat spots, struts
WORLD_V = "2"                                         # raise this when the way the grid or the flat spots are made changes
HG, X0G, X1G, RG_ = 6.0, 1560.0, 3790.0, 696.0; NGX, NGY = int((X1G - X0G) / HG) + 1, int(2 * RG_ / HG) + 1; ORG = np.array([X0G, -RG_, -RG_])
OTHERS = [m for m in L.MODULES if m != "small"]
NO_FOOT = re.compile(r"bolt|nut|sensor|plug_\d|igniter|flame|seal|gasket|hatch|shield|blanket|binding|lacing|wrap|band_h|harness|pressure_pipe|purge|drain|frost|rake|probe|tap_|fitting|spring|bellows|braid|trunnion|lug_|pin|louvre|door|liner|blade|vane|disc|shaft|brg|bearing|race|nozzle|skirt|coil|core_|sleeve|glass|foil|strut_tube|rod|link|motor|stem|rack|pinion|gear|terminal|jacket|coldring|plug_|spike|cowl_lip|clip|fuel_ring|ring_coolant|damper|sheet|cap_|tie|unison|actuator|thrust_ring_bolt")
FOOT_OK = re.compile(r"housing|casing|volute|shell|head_|motor_can")
def _wait():
    """In the one-command build (out/_build) the neighbours are built at the same time by a second worker: wait until each is up to date."""
    if "_build" not in ENG: return
    import subprocess, build as BB                                                    # noqa
def sources():
    """Makes this module follow its neighbours: the build tool rebuilds a module when anything it imports has changed."""
    import intake, cooler, core, pumps, heat, chambers, thrust, bypass, lines
    return [intake, cooler, core, pumps, heat, chambers, thrust, bypass, lines]
NB = r'''import numba as nb, numpy as np, heapq as hq
@nb.njit(cache=True)
def fill(V, F, occ, sx, sy, sz, cnt, h, ox, oy, oz):
    nx, ny, nz = occ.shape
    for t in range(len(F)):
        a, b, c = V[F[t, 0]], V[F[t, 1]], V[F[t, 2]]; m = 0.0
        for (p, q) in ((a, b), (b, c), (c, a)): m = max(m, abs(p[0] - q[0]), abs(p[1] - q[1]), abs(p[2] - q[2]))
        n = int(m / (h * .45)) + 1
        for i in range(n + 1):
            for j in range(n + 1 - i):
                u, v = i / n, j / n; w = 1 - u - v; x, y, z = a[0] * w + b[0] * u + c[0] * v, a[1] * w + b[1] * u + c[1] * v, a[2] * w + b[2] * u + c[2] * v; I, J, K = int(round((x - ox) / h)), int(round((y - oy) / h)), int(round((z - oz) / h))
                if 0 <= I < nx and 0 <= J < ny and 0 <= K < nz: occ[I, J, K] = 0; sx[I, J, K] += x; sy[I, J, K] += y; sz[I, J, K] += z; cnt[I, J, K] += 1
@nb.njit(cache=True)
def stamp(D, P, r, reach, h, ox, oy, oz):
    nx, ny, nz = D.shape
    for s in range(len(P) - 1):
        a, b = P[s], P[s + 1]; d = b - a; l2 = (d * d).sum() + 1e-9; q = r[s] + reach
        I0, I1 = max(0, int((min(a[0], b[0]) - q - ox) / h)), min(nx - 1, int((max(a[0], b[0]) + q - ox) / h) + 1); J0, J1 = max(0, int((min(a[1], b[1]) - q - oy) / h)), min(ny - 1, int((max(a[1], b[1]) + q - oy) / h) + 1); K0, K1 = max(0, int((min(a[2], b[2]) - q - oz) / h)), min(nz - 1, int((max(a[2], b[2]) + q - oz) / h) + 1)
        for i in range(I0, I1 + 1):
            for j in range(J0, J1 + 1):
                for k in range(K0, K1 + 1):
                    x, y, z = ox + i * h - a[0], oy + j * h - a[1], oz + k * h - a[2]; t = min(1.0, max(0.0, (x * d[0] + y * d[1] + z * d[2]) / l2)); x -= t * d[0]; y -= t * d[1]; z -= t * d[2]; e = (x * x + y * y + z * z) ** .5 - r[s]
                    if e < D[i, j, k]: D[i, j, k] = e
@nb.njit(cache=True)
def spots(V2, E, lo, hi, step, rmin):
    """Points inside a flat outline (edges E of 2-d points V2) that keep rmin from its edge."""
    res = []; nu = max(1, int((hi[0] - lo[0]) / step[0])); nv = max(1, int((hi[1] - lo[1]) / step[1]))
    for i in range(nu):
        for j in range(nv):
            x, y = lo[0] + (i + .5) * (hi[0] - lo[0]) / nu, lo[1] + (j + .5) * (hi[1] - lo[1]) / nv; ins = False; dm = 1e9
            for e in range(len(E)):
                a, b = V2[E[e, 0]], V2[E[e, 1]]
                if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]: ins = not ins
                dx, dy = b[0] - a[0], b[1] - a[1]; t = min(1.0, max(0.0, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy + 1e-12))); q = (x - a[0] - t * dx) ** 2 + (y - a[1] - t * dy) ** 2
                if q < dm: dm = q
                if dm < rmin * rmin: break
            if ins and dm >= rmin * rmin: res.append((x, y, dm ** .5))
    return res
@nb.njit(cache=True)
def astar(D, C, sx, sy, sz, goal, gx, gy, gz, need, far, wn, wf, free, h):
    """Cheapest way from voxel s to any voxel with goal=1 (or to g). Tight places cost more, open space costs more too, so lines follow the structure."""
    nx, ny, nz = D.shape; dist = np.full(D.shape, np.float32(1e30)); prev = np.full(D.shape, np.int8(-1)); q = [(0.0, sx, sy, sz)]; dist[sx, sy, sz] = 0; O = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]; n = 0; end = (-1, -1, -1)
    while len(q):
        f, i, j, k = hq.heappop(q); g = dist[i, j, k]; n += 1; H = 0.0 if gx < 0 else h * ((i - gx) ** 2 + (j - gy) ** 2 + (k - gz) ** 2) ** .5
        if f > g + H + 1e-2: continue
        if n > 3000000: break
        if goal[i, j, k] or (i == gx and j == gy and k == gz): end = (i, j, k); break
        for m in range(26):
            a, b, c = i + O[m][0], j + O[m][1], k + O[m][2]
            if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz: continue
            d = D[a, b, c]; ns = (a - sx) ** 2 + (b - sy) ** 2 + (c - sz) ** 2 <= free; ng = gx >= 0 and (a - gx) ** 2 + (b - gy) ** 2 + (c - gz) ** 2 <= free
            if d < (need * .5 if (ns or ng) else need): continue
            w = 1.0 + (wn * (need + 6 - d) / 6 if d < need + 6 else 0.0) + (wf * min(1.5, (d - far) / far) if d > far else 0.0); w = max(.55, w * C[a, b, c]); e = g + w * h * (O[m][0] ** 2 + O[m][1] ** 2 + O[m][2] ** 2) ** .5
            if e < dist[a, b, c] - 1e-4: dist[a, b, c] = e; prev[a, b, c] = m; hq.heappush(q, (e + (0.0 if gx < 0 else h * ((a - gx) ** 2 + (b - gy) ** 2 + (c - gz) ** 2) ** .5), a, b, c))
    R = []; i, j, k = end
    if i < 0: return R
    while True:
        R.append((i, j, k)); m = prev[i, j, k]
        if m < 0: break
        i, j, k = i - O[m][0], j - O[m][1], k - O[m][2]
    return R[::-1]
'''
def _numba():
    """The fast loops live in a small generated file, so that their compiled form is kept while this file changes."""
    os.makedirs(SCR, exist_ok=True); k = "small_nb_" + hashlib.sha256(NB.encode()).hexdigest()[:10]; f = f"{SCR}/{k}.py"
    if not os.path.exists(f): open(f + ".tmp", "w").write(NB); os.replace(f + ".tmp", f)
    import importlib.util as iu; q = iu.spec_from_file_location(k, f); m = iu.module_from_spec(q); sys.modules[k] = m; q.loader.exec_module(m); return m.fill, m.stamp, m.spots, m.astar
def world_key(items):
    import solids
    return hashlib.sha256((WORLD_V + "".join(f"{m}{os.path.getmtime(solids.C + '/' + m + '/meta.json')}{os.path.getsize(solids.C + '/' + m + '/meta.json')}" for m in OTHERS if os.path.exists(f"{solids.C}/{m}/meta.json"))).encode()).hexdigest()[:16]
class World:
    def __init__(s):
        import solids; s.sol = solids; s.items = [p for p in solids.metas([m for m in OTHERS if os.path.exists(f"{solids.C}/{m}/meta.json")])]; s.by = {p["id"]: p for p in s.items}; s.fill, s.stamp_, s.spots_, s.astar_ = _numba(); s.B = np.array([p["bbox"] for p in s.items])
        os.makedirs(SCR, exist_ok=True); f = f"{SCR}/world_{world_key(s.items)}.npz"
        if os.path.exists(f): z = np.load(f); s.D, s.FP, s.FN, s.FR, s.FI = (z[k] for k in ("D", "FP", "FN", "FR", "FI"))
        else:
            s._grid(); s._flats(); [os.remove(f"{SCR}/{q}") for q in os.listdir(SCR) if q.startswith("world_") and time.time() - os.path.getmtime(f"{SCR}/{q}") > 600]; np.savez(f + ".tmp.npz", D=s.D, FP=s.FP, FN=s.FN, FR=s.FR, FI=s.FI); os.replace(f + ".tmp.npz", f)
        from scipy.spatial import cKDTree
        s.KD = cKDTree(s.FP); s.C = np.ones(s.D.shape, np.float32); s.own = []; s._costs(); s.struts()
    def mesh(s, p): z = s.sol.proto(p["module"], p["proto"]); M = np.asarray(p["M"]); return z["v"] @ M[:3, :3].T + M[:3, 3], z["f"]
    def _grid(s):
        from scipy import ndimage; sh = (NGX, NGY, NGY); occ = np.ones(sh, np.uint8); c = [np.zeros(sh, np.float32) for _ in range(3)]; n = np.zeros(sh, np.float32)
        for p in s.items:
            b = np.array(p["bbox"])
            if b[3] < X0G or np.hypot(np.abs(b[[1, 4]]).max(), np.abs(b[[2, 5]]).max()) < 150: continue
            v, f = s.mesh(p); s.fill(v, f.astype(np.int64), occ, *c, n, HG, *ORG)
        ix = ndimage.distance_transform_edt(occ, return_distances=False, return_indices=True); ix = tuple(ix); d = np.zeros(sh, np.float32)
        for k in range(3): g = (c[k][ix] / n[ix]) - (ORG[k] + HG * np.arange(sh[k], dtype=np.float32)).reshape([-1 if i == k else 1 for i in range(3)]); d += g * g
        s.D = np.sqrt(d).astype(np.float32)
    def _flats(s):
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        cache, FP, FN, FR, FI = {}, [], [], [], []
        for ip, p in enumerate(s.items):
            b = np.array(p["bbox"])
            if p["cover"] or (NO_FOOT.search(p["id"].split("_", 1)[1]) and not FOOT_OK.search(p["id"])) or b[3] < 1600 or np.hypot(np.abs(b[[1, 4]]).max(), np.abs(b[[2, 5]]).max()) < 200: continue
            k = p["module"], p["proto"]
            if k not in cache:
                z = s.sol.proto(*k); v, f = z["v"], z["f"].astype(np.int64); a = v[f[:, 0]]; n = np.cross(v[f[:, 1]] - a, v[f[:, 2]] - a); A = np.linalg.norm(n, axis=1); n /= A[:, None] + 1e-12; off = (n * a).sum(1); E = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); T = np.tile(np.arange(len(f)), 3); o = np.lexsort((E[:, 1], E[:, 0])); E, T = E[o], T[o]
                same = (E[1:] == E[:-1]).all(1); i = np.flatnonzero(same); t0, t1 = T[i], T[i + 1]; ok = ((n[t0] * n[t1]).sum(1) > .999998) & (np.abs(off[t0] - off[t1]) < .02 + 1e-5 * np.abs(off[t0])); cc = connected_components(coo_matrix((np.ones(ok.sum()), (t0[ok], t1[ok])), shape=(len(f),) * 2), directed=False)[1]
                ar = np.bincount(cc, A / 2); good = np.flatnonzero(ar > 44); q = []
                inner = np.zeros(len(E), bool); inner[i[ok]] = True; inner[i[ok] + 1] = True; bE, bT = E[~inner], cc[T[~inner]]; oo = np.argsort(bT); bE, bT = bE[oo], bT[oo]; ts = np.searchsorted(bT, good); te = np.searchsorted(bT, good, "right"); big = np.zeros(cc.max() + 1, np.int64); big[cc] = np.arange(len(cc))
                for g, u0, u1 in zip(good, ts, te):
                    e = bE[u0:u1]; nn = n[big[g]]; iv, ie = np.unique(e, return_inverse=True); ie = ie.reshape(e.shape); pp = v[iv]; c0 = pp.mean(0); w = pp - c0; ed = pp[ie[:, 1]] - pp[ie[:, 0]]; u = ed[np.argmax((ed ** 2).sum(1))]; u = u / np.linalg.norm(u); vv = np.cross(nn, u); uv = np.stack([w @ u, w @ vv], 1); lo, hi = uv.min(0), uv.max(0)
                    if (hi - lo).min() < 7.2: continue
                    st = np.maximum(8.0, (hi - lo) / 40); r = s.spots_(uv, ie.astype(np.int64), lo, hi, np.where(hi - lo < 16, 100.0, st), 3.62); q += [(*(c0 + x * u + y * vv), *nn, d) for x, y, d in r]
                cache[k] = np.array(q, float).reshape(-1, 7)
            q = cache[k]
            if len(q): M = np.asarray(p["M"]); FP.append(q[:, :3] @ M[:3, :3].T + M[:3, 3]); FN.append(q[:, 3:6] @ M[:3, :3].T); FR.append(q[:, 6]); FI.append(np.full(len(q), ip))
        FP, FN, FR, FI = np.vstack(FP), np.vstack(FN), np.concatenate(FR), np.concatenate(FI); ok = (FP[:, 0] > X0G + 30) & (FP[:, 0] < X1G - 30) & (np.hypot(FP[:, 1], FP[:, 2]) > 205); FP, FN, FR, FI = FP[ok], FN[ok], FR[ok], FI[ok]
        ok = (s.at(FP + 7 * FN) > 4.6) & (s.at(FP + 14 * FN) > 8); s.FP, s.FN, s.FR, s.FI = FP[ok], FN[ok], FR[ok], FI[ok].astype(np.int32)
    def at(s, P):
        """Clear distance at points."""
        from scipy.ndimage import map_coordinates
        return map_coordinates(s.D, ((np.asarray(P, float) - ORG) / HG).T, order=1, mode="nearest")
    def vox(s, p): return tuple(int(c) for c in np.clip(np.round((np.asarray(p) - ORG) / HG), 0, [NGX - 1, NGY - 1, NGY - 1]))
    def _costs(s):
        """Hatches must come off, so nothing is routed over them; the hot burners are given a wide berth."""
        X = (ORG[0] + HG * np.arange(NGX))[:, None, None]; Y = (ORG[1] + HG * np.arange(NGY))[None, :, None]; Z = (ORG[2] + HG * np.arange(NGY))[None, None, :]; R = np.hypot(Y, Z); T = np.degrees(np.arctan2(Z, Y)) % 60; hx = ((X > 1736) & (X < 2050)) | ((X > 2060) & (X < 2374)); s.C *= np.where(hx & (np.abs(T - 30) < 27.0) & (R > 530), 6.0, 1.0).astype(np.float32); s.C *= np.where((R > 640), 4.0, 1.0).astype(np.float32)
        s.C *= np.where((X > 3570), 6.0, 1.0).astype(np.float32); s.C *= np.where((X < 2480) & (R < 545), 99.0, 1.0).astype(np.float32); s.D = np.where(R > 648 - 0 * X, np.minimum(s.D, 0), s.D)
    def struts(s):
        s.ST = []
        for p in s.items:
            if re.match(r"thrust_strut_tube_\d+$", p["id"]): v, f = s.mesh(p); c = v.mean(0); u = np.linalg.svd(v - c, full_matrices=False)[2][0]; u = u * np.sign(u[0]); q = (v - c) @ u; r = np.linalg.norm(v - c - q[:, None] * u, axis=1); s.ST.append((p["id"], c, u, float(np.sort(r)[-max(8, len(r) // 6)]), q.min(), q.max()))
    def near(s, box, pad=.3): b = np.asarray(box); return [s.items[i] for i in np.flatnonzero((s.B[:, :3] <= b[3:] + pad).all(1) & (s.B[:, 3:] >= b[:3] - pad).all(1))]
    def clash(s, m, skip=(), lim=.6):
        """Exact: ids of neighbours (and own parts) that a solid would run into."""
        bb = np.array(m.bounding_box()); r = []
        for p in s.near(bb):
            if p["id"] in skip: continue
            q = s.sol.solid(p, p["tris"] > 60000); lo, hi = np.maximum(bb[:3], np.array(p["bbox"])[:3]) - 1, np.minimum(bb[3:], np.array(p["bbox"])[3:]) + 1
            if p["tris"] > 3000: q = q ^ Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
            if not q.is_empty() and (m ^ q).volume() > lim: r.append(p["id"])
        for i, q, b in s.own:
            if i not in skip and (b[:3] <= bb[3:]).all() and (b[3:] >= bb[:3]).all() and (m ^ q).volume() > lim: r.append(i)
        return r
    def keep(s, id, m, pts=None, r=None, reach=60.0):
        """Remember a part of our own so that later lines stay clear of it."""
        s.own.append((id, m, np.array(m.bounding_box())))
        if pts is None: b = np.array(m.bounding_box()); c = (b[:3] + b[3:]) / 2; h = (b[3:] - b[:3]) / 2; k = np.argsort(h)[-1]; q = np.sort(h)[:2]; e = np.eye(3)[k] * max(0, h[k] - q.max()); pts = np.array([c - e, c + e + 1e-3]); r = np.linalg.norm(q) * .8
        pts = np.asarray(pts, float); s.stamp_(s.D, pts, np.broadcast_to(np.asarray(r, float), (len(pts),)).astype(float).copy(), reach, HG, *ORG)
    def path(s, a, b, r, clear=3.0, far=34.0, wn=2.5, wf=1.2, goal=None):
        """Coarse way from a to b (or to any marked voxel)."""
        A = s.vox(a); Bv = (-1, -1, -1) if goal is not None else s.vox(b); g = goal if goal is not None else np.zeros((1, 1, 1), np.uint8)
        if goal is None: g = s.zero
        q = s.astar_(s.D, s.C, *A, g, *Bv, r + clear, far, wn, wf, 36, HG)
        if not len(q): return None
        P = ORG + HG * np.array(q, float); P[0] = a
        if goal is None: P[-1] = b
        return s.relax(P, r + clear)
    @property
    def zero(s):
        if not hasattr(s, "_z"): s._z = np.zeros(s.D.shape, np.uint8)
        return s._z
    def relax(s, P, need, it=60):
        """Draws the staircase of the grid tight without getting closer to anything than needed."""
        for _ in range(it):
            Q = P.copy(); Q[1:-1] = .25 * P[:-2] + .5 * P[1:-1] + .25 * P[2:]; d0, d1 = s.at(P), s.at(Q); ok = (d1 >= need) | (d1 >= d0); ok[[0, -1]] = False; P = np.where(ok[:, None], Q, P)
        return P
# == WORLD CODE END

# ================================================================== fittings of the looms
CL, WC = 1.4, 9.0                                     # clip band thickness and width
POST = [3.0, 7.0, 12.0, 18.0, 26.0, 36.0, 48.0]       # stand-off heights of the clips
def ap(r, n): return r / np.cos(np.pi / n)            # corner radius of an n-sided bore that a round thing of radius r just touches
def clip_z(r): return r + 5.8
def pclip(r, h):
    """Loop clamp on a stand-off. Origin on the flat it stands on; y outwards; the cable runs along x at (h + r + CL, clip_z)."""
    z = clip_z(r); y = h + r + CL; ro = r + CL; n = 20 if r > 6 else 16
    return cut(U(out(rev([(0, 0), (1.2, 0), (2.4, 0), (h + .2, 0), (h + .2, 2.7), (2.6, 2.7), (1.2, 3.5), (0, 3.5)][0:1] + [(h + .2, 0), (h + .2, 2.7), (2.6, 2.7), (1.2, 3.5), (0, 3.5)], 12), 0, 0), cbox((-4, h, -4.2), (4, h + 1.3, z), .3), hull([cbox((-4, h + 1.2, -4.2), (4, h + 2.5, 2.5), .3), cbox((-4, h + 1.2, z - ro * .75), (4, h + 3.4, z - ro * .6), .3)]), move(cyl(ro, -WC / 2, WC / 2, n), 0, y, z), out(hexhead(4), 0, h + 2.4)), move(cyl(ap(r, 24), -9, 9, 24), 0, y, z))
GAPS = 8.0                                            # metal between strut and cable in a strut clamp
def sclip(R, r):
    """Clamp that grips a round strut (along x) and carries a cable beside it. Slit on both sides, so it springs open."""
    d = R + r + GAPS; o = hull([cyl(R + 2.4, -6, 6, 36), move(cyl(r + 2.2, -6, 6, 24), 0, d)]); f = [put(U(rod(3.1, 0, 2.2, .5, 12), prism(ngon(2.9, 6), 2, 4.6)), aim((0, R + GAPS / 2, s * (min(R, r) * .5 + 5.2 + abs(R - r) * .32)), (0, 0, s))) for s in (-1, 1)]
    return cut(U(o, f), cyl(ap(R, 48), -9, 9, 48), move(cyl(ap(r, 24), -9, 9, 24), 0, d), cbox((-9, -R - 9, -.5), (9, -R + 2, .5), .1), cbox((-9, d, -.5), (9, d + r + 9, .5), .1))
def plug(rs, ro, L_, rc, sk=4.0):
    """Cable plug: ribbed coupling ring that slips over the socket barrel (radius rs), backshell, ribbed strain relief. Mates at x=0, cable starts at x=L_."""
    a = np.arange(28) * 2 * np.pi / 28; w = L_ * .42; k = np.stack([np.where(np.arange(28) % 2, ro, ro * .93) * np.cos(a), np.where(np.arange(28) % 2, ro, ro * .93) * np.sin(a)], 1)
    m = U(prism(k, 0, w), rev([(w - .1, 0), (w + 1.5, 0), (L_, 0), (L_, rc + 1.1), (L_ * .72, rc + 1.5), (L_ * .68, ro * .7), (w + 2, ro * .82), (w - .1, ro * .86)][0:1] + [(L_, 0), (L_, rc + 1.1), (L_ * .72, rc + 1.5), (L_ * .68, ro * .7), (w + 2, ro * .82), (w - .1, ro * .86)], 20), [tube(rc + 2.1, rc * .5, x, x + 1.6, 16) for x in np.linspace(L_ * .76, L_ - 2.4, 2 if L_ < 34 else 3)])
    return U(m, cut(prism(k, -sk, .1), cyl(rs, -sk - 1, 1, 24))) if sk else m
def elbow(rs, ro, rc, sk=4.0):
    """The same plug with its backshell bent a quarter turn: the cable leaves along +y from (EX, EY)."""
    a = np.arange(28) * 2 * np.pi / 28; k = np.stack([np.where(np.arange(28) % 2, ro, ro * .93) * np.cos(a), np.where(np.arange(28) % 2, ro, ro * .93) * np.sin(a)], 1); q = np.linspace(0, 90, 6) * D2R; R = ro * .75; rb = ro * .72; b = np.array([(9, 0, 0)] + [(10 + R * np.sin(t), R * (1 - np.cos(t)), 0) for t in q] + [(10 + R, R + 3, 0)])
    m = U(prism(k, 0, 9.2), sweep(b, rb, 0, 14), out(rev([(R + 2, 0), (R + 14, 0), (R + 14, rc + 1.1), (R + 5, rc + 1.5), (R + 4, rb), (R + 2, rb)], 16), 10 + R, 0), [out(tube(rc + 2.0, rc * .5, R + y, R + y + 1.5, 16), 10 + R, 0) for y in (7.5, 11)])
    return U(m, cut(prism(k, -sk, .1), cyl(rs, -sk - 1, 1, 24))) if sk else m
def elbow_end(ro): R = ro * .75; return np.array([10 + R, R + 14, 0.])
HB_, SOCKD, ANG = 17.0, 5.0, 36.0                     # breakout boot: half length, depth of the sockets, angle of the branches
def stub_len(ri): return (ri + 2.6) / np.sin(ANG * D2R) + 9.0
def boot(ri, ro_, phis, rb):
    """Moulded branch-out: the trunk enters at -x, a thinner trunk leaves at +x (none if ro_=0), branches leave forwards at angles phis."""
    B = ri + 2.6; end = [(HB_, 0), (HB_, ro_ + 1.6), (HB_ - 5, ro_ + 2.2)] if ro_ else [(HB_, 0), (HB_ - 2, B * .55)]; m = [rev([(-HB_, 0)] + end + [(HB_ * .4, B), (-HB_ * .4, B), (-HB_ + 5, ri + 2.0), (-HB_, ri + 1.6)], 20)]; c = [cyl(ap(ri, 24), -HB_ - 1, -HB_ + SOCKD, 24)] + ([cyl(ap(ro_, 24), HB_ - SOCKD, HB_ + 1, 24)] if ro_ else []); Ls = stub_len(ri)
    for f in phis: M = rx(f) @ aim((-2, 0, 0), (np.cos(ANG * D2R), np.sin(ANG * D2R), 0), (0, 0, 1)); m.append(put(rev([(0, 0), (Ls, 0), (Ls, rb + 1.4), (Ls - 7, rb + 1.8), (Ls * .45, min(B * .8, rb + 5)), (0, min(B * .8, rb + 5))], 14), M)); c.append(put(cyl(ap(rb, 24), Ls - SOCKD, Ls + 1, 24), M))
    return cut(U(m), c)
def tie(r): return U(cut(cbox((-2.4, r - 1, -2.6), (2.4, r + 2.4, 2.6), .5), cyl(ap(r, 24), -5, 5, 24)), tube(r + 1.0, ap(r, 24), -2, 2, 24))
# ================================================================== drawing a line through its stations
def st(p, a, h=5.0): a = np.asarray(a, float); return dict(p=np.asarray(p, float), a=a / np.linalg.norm(a), h=h)
def curve(S, sag=.012, seg_=17.0):
    """Smooth line through stations (place, direction, straight half length): exact and straight inside every clip, a free hanging curve between."""
    out_ = [S[0]["p"] - S[0]["a"] * S[0]["h"]]; own = [0]
    for i, (u, v) in enumerate(zip(S[:-1], S[1:])):
        p, q = u["p"] + u["a"] * u["h"], v["p"] - v["a"] * v["h"]; L_ = np.linalg.norm(q - p); t0, t1 = u["a"] * L_, v["a"] * L_; k = (q - p) / (L_ + 1e-9); turn = np.degrees(np.arccos(np.clip(u["a"] @ k, -1, 1)) + np.arccos(np.clip(v["a"] @ k, -1, 1))); n = int(np.clip(np.ceil(max(turn / 13, L_ / 60)), 1, 14))
        if np.linalg.norm(p - out_[-1]) > .5: out_.append(p); own.append(i)
        w = np.linspace(0, 1, n + 1)[1:, None]; H = (2 * w ** 3 - 3 * w ** 2 + 1) * p + (w ** 3 - 2 * w ** 2 + w) * t0 + (-2 * w ** 3 + 3 * w ** 2) * q + (w ** 3 - w ** 2) * t1; H[:, 2] -= (sag * L_ * 16 * (w * (1 - w)) ** 2)[:, 0]
        for z in H:
            if np.linalg.norm(z - out_[-1]) > .5: out_.append(z); own.append(i)
    e = S[-1]["p"] + S[-1]["a"] * S[-1]["h"]
    if np.linalg.norm(e - out_[-1]) > .5: out_.append(e)
    return np.array(out_)
def arc(P): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
def on(P, s): S = arc(P); return np.array([np.interp(s, S, P[:, k]) for k in range(3)])
def tang(P, s, d=16.0): v = on(P, s + d) - on(P, s - d); return v / np.linalg.norm(v)
def tip(W, id, hint, rel=True):
    """Free end of a neighbour's plug or fitting: (centre, direction, radius, barrel radius just behind it), found from its real shape. hint = rough direction in engine axes."""
    p = W.by[id]; v, f = W.mesh(p); a = v[f[:, 0]]; n = np.cross(v[f[:, 1]] - a, v[f[:, 2]] - a); A = np.linalg.norm(n, axis=1) / 2; n /= 2 * A[:, None] + 1e-12; h = np.asarray(hint, float); h = h / np.linalg.norm(h); ok = (n @ h > .88) & (A > .3); best = None
    for i in np.flatnonzero(ok)[np.argsort(-A[ok])][:60]:
        d = (v - a[i]) @ n[i]
        if d.max() > .06: continue
        q = v[d > -.06]; q = np.unique(np.round(q, 3), axis=0); lo = q.mean(0); r = np.linalg.norm(q - lo, axis=1); s = (n[i] @ h) ** 6 * A[ok & (np.abs(((v[f].mean(1)) - a[i]) @ n[i]) < .06)].sum()
        if best is None or s > best[0]: best = (s, lo, n[i], r.max(), d)
    if best is None: raise KeyError(f"no free end on {id}")
    s, c, d, r, dd = best; near = (dd > -4.6) & (np.linalg.norm(v - c - np.outer((v - c) @ d, d), axis=1) < 14); rb = np.linalg.norm(v[near] - c - np.outer((v[near] - c) @ d, d), axis=1).max() if near.any() else 99.0; return c, d, r, rb
# ================================================================== the router
class Log(list):
    def append(s, x): super().append(x); s.say(x)
    def __iadd__(s, q): [s.append(x) for x in q]; return s
    def say(s, x):
        if os.environ.get("SMALL_LOG"): print(f"{time.process_time():6.1f}", x, flush=True)
class Loom:
    """Everything that is laid through the free space: keeps the parts, the clearances and an honest list of what did not fit."""
    def __init__(s, W, add, pr): s.W, s.add, s.pr, s.miss, s.n, s.log = W, add, pr, [], {}, Log()
    def num(s, k): s.n[k] = s.n.get(k, 0) + 1; return s.n[k]
    def clip_at(s, Q, SQ, lo, hi, want, r, avoid=(), tie_="cable"):
        """Best real foothold for a clip between arc positions lo..hi of a coarse way Q."""
        W = s.W; sm = np.arange(lo, hi + 1, 9.0)
        if len(sm) < 1: return None
        P = np.stack([np.interp(sm, SQ, Q[:, k]) for k in range(3)], 1); T = np.array([tang(Q, u) for u in sm]); cand = []; reach = 40 + r
        I = sorted(set(sum(W.KD.query_ball_point(P, reach), []))); H = np.array(POST)
        if I:
            I = np.array(I); f, n = W.FP[I], W.FN[I]; dd = ((f[:, None] - P[None]) ** 2).sum(2); j = dd.argmin(1); t = T[j]; tn = (t * n).sum(1); a = t - tn[:, None] * n; an = np.linalg.norm(a, axis=1); a /= an[:, None] + 1e-9; b = np.cross(a, n)
            for sg in (-1, 1):
                for h in H:
                    c = f + n * (h + r + CL) + sg * b * clip_z(r); e = c - P[j]; e -= (e * t).sum(1)[:, None] * t; off = np.linalg.norm(e, axis=1); ok = (an > .8) & (off < 30) & (W.at(c) > r + 2.0) & (W.at(c + 11 * a) > r + 1.6) & (W.at(c - 11 * a) > r + 1.6)
                    if ok.any(): sc = off + .22 * np.abs(sm[j] - want) + .3 * h + 60 * (1 - an); [cand.append((sc[i], "p", h, f[i], n[i], a[i], sg, c[i], sm[j[i]], W.FI[I[i]])) for i in np.flatnonzero(ok)]
        for id, c0, u, R, q0, q1 in W.ST:
            d = P - c0; q = d @ u; e = d - q[:, None] * u; rr = np.linalg.norm(e, axis=1); tt = np.abs(T @ u)
            for i in np.flatnonzero((q > q0 + 12) & (q < q1 - 12) & (rr < R + r + GAPS + 45) & (tt > .85)):
                e0 = e[i] / (rr[i] + 1e-9); w = np.cross(u, e0)
                for ph in np.arange(-150, 181, 30.): y = np.cos(ph * D2R) * e0 + np.sin(ph * D2R) * w; c = c0 + q[i] * u + y * (R + r + GAPS); cand.append((np.linalg.norm(c - P[i]) + .22 * abs(sm[i] - want) - 14 + 40 * (1 - tt[i]), "s", R, c0 + q[i] * u, y, u * np.sign(T[i] @ u), 1, c, sm[i], id))
        cand.sort(key=lambda q: q[0]); tried = 0
        for sc, kind, h, f, n, a, sg, c, sj, fi in cand:
            if tried > 14: break
            if any(np.linalg.norm(c - x) < y for x, y in avoid) or W.at([c])[0] < r + 1.8: continue
            if kind == "s" and (W.at([c, c + 13 * a, c - 13 * a]) < r + 2).any(): continue
            tried += 1; M = np.eye(4); X = a * sg if kind == "p" else a; M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = X, n, np.cross(X, n), f; key = ("pclip", r, h) if kind == "p" else ("sclip", round(h, 2), r); pr = s.pr(key, (lambda: pclip(r, h)) if kind == "p" else (lambda: sclip(h, r)), finish="machined"); m = pr.solid.transform(M[:3, :4])
            if W.clash(m): continue
            return dict(st(c, a, 6.0), kind=kind, pr=pr, M=M, m=m, s=sj, foot=W.items[fi]["id"] if kind == "p" else fi, n=n)
        return None
    def clips(s, Q, r_of, s0, s1, avoid=(), gap=(85, 125, 175)):
        """Clips along Q from arc s0 to s1. r_of(s) = cable radius there. avoid = arc intervals kept free."""
        SQ = arc(Q); out_, c, miss = [], s0, 0
        while s1 - c > gap[2] * .8:
            lo, hi = c + gap[0], min(c + gap[2], s1 - 38); best = None
            if hi - lo < 10: break
            for a, b in s._free(lo, hi, avoid):
                q = s.clip_at(Q, SQ, a, b, c + gap[1], r_of((a + b) / 2)); best = q or best
                if q: break
            if best is None: c += gap[1] * .8; miss += 1; continue
            out_.append(best); c = best["s"]; s.W.keep(f"_clip{id(best)}", best["m"], np.array([best["M"][:3, 3] + best["n"] * 2, best["p"]]), 4.0) if best["kind"] == "p" else s.W.keep(f"_clip{id(best)}", best["m"])
        return out_
    @staticmethod
    def _free(lo, hi, avoid):
        cur = [(lo, hi)]
        for a, b in avoid: cur = [z for x, y in cur for z in ((x, min(y, a)), (max(x, b), y)) if z[1] - z[0] > 1]
        return sorted(cur, key=lambda z: -(z[1] - z[0]))
    def fit(s, S, Q, r, need=1.2, depth=3):
        """Adds a free waypoint from the coarse way wherever the smooth line would come too near to something."""
        SQ = arc(Q)
        for _ in range(depth):
            new, bad = [S[0]], False
            for u, v in zip(S[:-1], S[1:]):
                P = curve([u, v]); X = np.vstack([P[:-1] * (1 - w) + P[1:] * w for w in (0, .5)] + [P[-1:]]); L_ = np.linalg.norm(u["p"] - v["p"])
                if W_at_min(s.W, X[2:-2], r + need) and L_ > 34:
                    a, b = u.get("s"), v.get("s")
                    if a is None: a = SQ[np.argmin(((Q - u["p"]) ** 2).sum(1))]
                    if b is None: b = SQ[np.argmin(((Q - v["p"]) ** 2).sum(1))]
                    m = (a + b) / 2; w = dict(st(on(Q, m), tang(Q, m), 1.0), s=m, free=True); new.append(w); bad = True
                new.append(v)
            S = new
            if not bad: break
        return S
    def put_clips(s, C, name, tag, ex):
        for c in C: i = s.num("clip"); s.add(f"clip_{i:03d}", f"{'Strut clamp' if c['kind'] == 's' else 'Loop clip'} {i}", "Grips the strut and carries the cable beside it." if c["kind"] == "s" else "Holds the line at a fixed distance from the metal so that it cannot shake or rub.", ALI if c["kind"] == "s" else SS, c["pr"], c["M"], ex(c["p"], 90), [c["foot"], f"small_{tag}"])
    def line(s, id, name, fn, mat, S, r, to, ex, ri=0.0, n=None, reach=70):
        P = curve(S); m = sweep(P, r, ri, n or (8 if r < 3 else 10 if r < 6 else 14)); hit = s.W.clash(m, skip=()); s.log += [f"{id} runs into {h}" for h in hit]; s.add(id, name, fn, mat, Proto(m), None, ex(P[len(P) // 2], 140), to); s.W.keep("small_" + id, m, P, r, reach); return P
    # ---------------------------------------------------------------- whole looms
    SIZES = [2.2, 3.2, 4.2, 5.2, 6.4, 7.6, 9.0, 10.4]
    @classmethod
    def size(c, n, rw=2.2): return min([q for q in c.SIZES if q >= 1.02 * rw * n ** .55] or [c.SIZES[-1]])
    def tipframe(s, id, hint):
        c, d, r, rb = tip(s.W, id, hint); rs = np.ceil((rb + .3) * 2) / 2; return dict(id=id, c=c, d=d, r=r, rs=rs if rs <= 8 else None)
    def ending(s, T, rc, name=""):
        """Chooses a straight or a bent plug for a free end so that the plug and the first bit of cable are clear. Returns the station where the cable starts (pointing away from the plug)."""
        W = s.W; rs = T["rs"]; ro = max(7.6, (rs or 0) + 2.2, rc + 3.4); sk = 4.0 if rs else 0.0; c, d = T["c"], T["d"]; opt = []
        Lp = 27.0 if rc < 4 else 36.0; x = np.arange(4, Lp + 26, 5.0); opt.append((W.at(c + d * x[:, None]).clip(0, ro + 5).min() + 1.5, "plug", None, Lp)); u = np.cross(d, [1., 0, 0] if abs(d[0]) < .8 else [0, 0, 1.]); u /= np.linalg.norm(u); w = np.cross(d, u); E = elbow_end(ro)
        for ph in range(0, 360, 30): y = np.cos(ph * D2R) * u + np.sin(ph * D2R) * w; X = [c + d * 6, c + d * E[0]] + [c + d * E[0] + y * z for z in (E[1] * .5, E[1], E[1] + 14, E[1] + 28)]; opt.append((W.at(X).clip(0, ro + 5).min() + .4 * max(0, y[0] * -1), "elbow", y, 0))
        opt.sort(key=lambda q: -q[0])
        for sc, kind, y, _ in opt[:7]:
            M = np.eye(4); M[:3, 0] = d; M[:3, 3] = c
            if kind == "plug": M[:3, 1], M[:3, 2] = u, w; pr = s.pr(("plug", rs, ro, Lp, rc), lambda: plug(rs, ro, Lp, rc, sk), finish="machined"); S = st(c + d * (Lp + 5), d, 5)
            else: M[:3, 1], M[:3, 2] = y, np.cross(d, y); pr = s.pr(("elbow", rs, ro, rc), lambda: elbow(rs, ro, rc, sk), finish="machined"); S = st(c + d * E[0] + y * (E[1] + 5), y, 5)
            m = pr.solid.transform(M[:3, :4]); hit = W.clash(m)
            if not hit: return dict(S=S, pr=pr, M=M, m=m, T=T, kind=kind)
        return None
    def end_part(s, E, what, tag, ex, mat=SS):
        i = s.num("plug"); id = f"plug_{i:03d}"; s.add(id, f"Cable plug {i}, {what}", "Joins the cable to " + what + " and can be unscrewed by hand.", mat, E["pr"], E["M"], ex(E["S"]["p"], 190), [E["T"]["id"]]); s.W.keep("small_" + id, E["m"]); return "small_" + id
    def loom(s, tag, name, start, guide, nets, mats, rw=2.2, ex=None, rmax=99, tail=True, end=None):
        """start = station where the trunk leaves its plug; guide = points the trunk passes near; nets = [(id, hint, words, material)]. Lays the trunk, its branch-outs, clips and all branches."""
        W = s.W; ex = ex or (lambda p, d: tuple(np.r_[0, p[1:] / np.linalg.norm(p[1:]) * d])); n0 = max(1, len(nets)); r0 = min(s.size(n0, rw), rmax); Q = [start["p"] + start["a"] * start["h"]]; Q = np.array([start["p"], Q[0] + start["a"] * 8]); G_ = [np.asarray(g, float) for g in guide]
        for g in G_:
            g = s.free(g, r0 + 5); p = W.path(Q[-1], g, r0, 3.5)
            if p is None: s.log.append(f"{tag}: trunk cannot reach {np.round(g)}"); continue
            Q = np.vstack([Q, p[1:]])
        Q = W.relax(Q, r0 + 3.5, 80); SQ = arc(Q); Lq = SQ[-1]
        # every net looks for its shortest way to the trunk
        goal = np.zeros(W.D.shape, np.uint8); ss = np.arange(70, Lq - 4, 5.0); X = np.array([on(Q, q) for q in ss]); V = np.array([W.vox(x) for x in X]); goal[tuple(V.T)] = 1; found = []
        for id, hint, words, mat in nets:
            if id not in W.by and not isinstance(hint, dict): s.log.append(f"{tag}: no part {id}"); continue
            try: T = hint if isinstance(hint, dict) else s.tipframe(id, hint)
            except KeyError as e: s.log.append(str(e)); continue
            E = s.ending(T, rw)
            if E is None: s.log.append(f"{tag}: no room for a plug on {id}"); continue
            a = E["S"]["p"] + E["S"]["a"] * 8; p = W.path(a, None, rw, 2.6, goal=goal)
            if p is None: s.log.append(f"{tag}: no way to {id}"); continue
            j = np.argmin(((X - p[-1]) ** 2).sum(1)); found.append(dict(E=E, p=p, s=ss[j], len=arc(p)[-1], words=words, mat=mat, id=id)); W.keep(f"_plug_{id}", E["m"])
        if not found: s.log.append(f"{tag}: nothing to connect"); return
        s.log.say(f"{tag}: trunk {Lq:.0f} mm, {len(found)} of {len(nets)} nets found their way"); found.sort(key=lambda q: q["s"]); B = []                                     # group them at branch-outs
        for q in found:
            sb = max(85.0, q["s"] - 25)
            if B and (sb - B[-1]["s"] < 58) and len(B[-1]["q"]) < 3: B[-1]["q"].append(q)
            elif B and sb - B[-1]["s"] < 58: B.append(dict(s=B[-1]["s"] + 60, q=[q]))
            else: B.append(dict(s=sb, q=[q]))
        left = len(found); Lend = B[-1]["s"]
        for b in B: b["n_in"] = left; left -= len(b["q"]); b["n_out"] = left; b["rin"] = min(s.size(b["n_in"], rw), rmax); b["rout"] = min(s.size(left, rw), rmax) if left else 0
        if Lend > Lq - 12: over = Lend - Lq + 14; [b.__setitem__("s", b["s"] - over * (b["s"] / Lend)) for b in B]
        S = [start]; pieces = []; r_of = lambda u: next((b["rin"] for b in B if u <= b["s"]), B[-1]["rin"]); av = [(b["s"] - 34, b["s"] + 34) for b in B]
        for b in B:
            c, a = on(Q, b["s"]), tang(Q, b["s"], 22); b["S"] = dict(st(c, a, HB_ - SOCKD), s=b["s"]); u = np.cross(a, [0, 0, 1.] if abs(a[2]) < .8 else [0, 1., 0]); u /= np.linalg.norm(u); w = np.cross(a, u); ph = []
            for q in b["q"]:
                P = q["p"]; k = np.argmin(np.abs(arc(P)[-1] - arc(P) - 45)); v = P[k] - c - a * 10; f0 = np.degrees(np.arctan2(v @ w, v @ u)); Ls = stub_len(b["rin"]); bst = None
                for df in range(-180, 180, 20):
                    f = f0 + df; e = np.cos(f * D2R) * u + np.sin(f * D2R) * w; dd = np.cos(ANG * D2R) * a + np.sin(ANG * D2R) * e
                    if any(abs((f - g + 180) % 360 - 180) < 62 for g in ph): continue
                    x = [c - 2 * a + dd * (Ls + z) for z in (0, 12, 26)]; sc = np.clip(W.at(x), 0, rw + 6).sum() * 3 - abs(df) * .12
                    if bst is None or sc > bst[0]: bst = (sc, f)
                ph.append(bst[1]); 
            b["ph"] = ph; b["u"], b["w"] = u, w; e0 = np.cos(ph[0] * D2R) * u + np.sin(ph[0] * D2R) * w; M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = a, e0, np.cross(a, e0), c; rel = tuple(int(round((f - ph[0]) / 5) * 5) % 360 for f in ph); b["M"] = M; b["rel"] = rel; b["pr"] = s.pr(("boot", b["rin"], b["rout"], rel, rw), lambda: boot(b["rin"], b["rout"], rel, rw)); b["m"] = b["pr"].solid.transform(M[:3, :4]); W.keep(f"_boot{tag}{len(pieces)}", b["m"])
        s.log.say(f"{tag}: {len(B)} branch-outs"); C = s.clips(Q, r_of, 26, B[-1]["s"] - 20, av); allS = sorted([dict(c) for c in C] + [b["S"] for b in B], key=lambda q: q["s"]); bs = {b["s"]: b for b in B}; cur = [start]; k = 0; tm = mats[0]; prev = None; tid = f"{tag}_trunk_1"
        for q in allS:
            cur.append(q); b = bs.get(q["s"])
            if b is None: q["_t"] = f"{tag}_trunk_{k+1}"; continue
            k += 1; me = f"{tag}_trunk_{k}"; F = s.fit(cur, Q, b["rin"], 1.0); to = [f"small_{tag}_boot_{k}"] + ([prev] if prev else []); P = s.line(me, f"{name}, part {k}", "Carries the wires of many sensors and valves in one bundle.", tm, F, b["rin"], to, ex); mids = [c["p"] for c in cur]; b["id"] = f"small_{tag}_boot_{k}"
            s.add(f"{tag}_boot_{k}", f"{name}, branch-out {k}", "Moulded piece where single cables leave the bundle.", CAB if tm != CAB else POLY, b["pr"], b["M"], ex(q["p"], 170), ["small_" + me]); W.own = [o for o in W.own if o[0] != f"_boot{tag}{0}" or True]; prev = b["id"]
            if b["rin"] > 4: 
                a_ = arc(P)
                for z in np.arange(40, a_[-1] - 25, 78.0):
                    p, d = on(P, z), tang(P, z, 3.0)
                    if min(np.linalg.norm(p - m) for m in mids) < 22: continue
                    M = np.eye(4); u = np.cross(d, [0, 0, 1.] if abs(d[2]) < .8 else [0, 1., 0]); u /= np.linalg.norm(u); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = d, u, np.cross(d, u), p; i = s.num("tie"); s.add(f"tie_{i:03d}", f"Cable tie {i}", "Keeps the bundle round and tight.", GLASS, s.pr(("tie", b["rin"]), lambda: tie(b["rin"])), M, ex(p, 175), ["small_" + me])
            cur = [dict(q)]
        s.log.say(f"{tag}: trunk laid, {len(C)} clips")
        for c in allS:
            if "kind" in c: s.put_clips([c], name, c["_t"], ex)
        for b in B:
            for q, f in zip(b["q"], b["rel"]):
                R3 = b["M"][:3, :3]; dl = np.array([np.cos(ANG * D2R), np.sin(ANG * D2R) * np.cos(f * D2R), np.sin(ANG * D2R) * np.sin(f * D2R)]); dd = R3 @ dl; e = b["M"][:3, 3] - 2 * R3[:, 0] + dd * (stub_len(b["rin"]) - SOCKD); s.branch(tag, q, st(e + dd * 6, dd, 6), rw, b["id"], ex)
    def branch(s, tag, q, A, rc, frm, ex):
        W = s.W; E = q["E"]; W.own = [o for o in W.own if o[0] != f"_plug_{q['id']}"]; a = A["p"] + A["a"] * 8; z = E["S"]["p"] + E["S"]["a"] * 7; p = W.path(a, z, rc, 2.6)
        if p is None: p = W.path(a, z, rc, 1.2)
        if p is None: s.log.append(f"{tag}: branch to {q['id']} finds no way"); return
        pl = s.end_part(E, q["words"], tag, ex); Q = np.vstack([A["p"], p, E["S"]["p"]]); Lq = arc(Q)[-1]; C = s.clips(Q, lambda u: rc, 20, Lq - 12) if Lq > 125 else []; B_ = dict(E["S"]); B_["a"] = -B_["a"]; S = s.fit([A] + C + [B_], Q, rc, 1.0); i = s.num("cable"); s.line(f"cable_{i:03d}", f"Cable {i} to {q['words']}", "Carries the signal or the current for " + q["words"] + ".", q["mat"], S, rc, [frm, pl], ex); s.put_clips(C, "", f"cable_{i:03d}", ex)
    def direct(s, id, name, fn, words, EA, EB, rc, mat, ex, guide=()):
        """One cable from plug to plug."""
        W = s.W; Q = np.array([EA["S"]["p"], EA["S"]["p"] + EA["S"]["a"] * 9])
        for g in [s.free(g, rc + 4) for g in guide] + [EB["S"]["p"] + EB["S"]["a"] * 9]:
            p = W.path(Q[-1], g, rc, 3.0); p = W.path(Q[-1], g, rc, 1.5) if p is None else p
            if p is None: s.log.append(f"{id}: no way"); return
            Q = np.vstack([Q, p[1:]])
        Q = np.vstack([Q, EB["S"]["p"]]); Q = W.relax(Q, rc + 3, 60); L_ = arc(Q)[-1]; to = [s.end_part(EA, words[0], id, ex), s.end_part(EB, words[1], id, ex)]; C = s.clips(Q, lambda u: rc, 24, L_ - 16, gap=(90, 135, 190)); s.line(id, name, fn, mat, s.fit([EA["S"]] + C + [dict(EB["S"], a=-EB["S"]["a"])], Q, rc, 1.0), rc, to, ex); s.put_clips(C, "", id, ex)
    def free(s, g, need):
        """Moves a guide point to the nearest place with enough room."""
        W = s.W; v = np.array(W.vox(g)); k = 9; I = np.array([(i, j, l) for i in range(-k, k + 1) for j in range(-k, k + 1) for l in range(-k, k + 1)]); I = I[np.argsort((I ** 2).sum(1), kind="stable")]; J = np.clip(v + I, 0, np.array(W.D.shape) - 1); d = W.D[tuple(J.T)]; ok = np.flatnonzero(d >= need); return ORG + HG * J[ok[0] if len(ok) else np.argmax(d)]
def W_at_min(W, X, v): return len(X) > 0 and W.at(X).min() < v
def rad_of(W, id):
    if id not in W.by: return np.array([1., 0, 0])
    """Rough outward direction of a part that sits on a rocket chamber: square to the chamber's own axis."""
    v, _ = W.mesh(W.by[id]); c = v.mean(0); k = int(id[-2:]) - 1; F = L.chamber_frame(k); q = (np.linalg.inv(F) @ np.r_[c, 1])[:3]; return F[:3, :3] @ np.array([0, q[1], q[2]])
def axis_of(W, id, k=0): return np.asarray(W.by[id]["M"])[:3, k] if id in W.by else np.array([1., 0, 0])
def some(W, rx_, n, words):
    """The first n parts whose id matches and that really measure something, with numbered words."""
    q = [i for i in sorted(W.by) if re.match(rx_, i) and not W.by[i]["function"].startswith("Closes")][:n]; return [(i, axis_of(W, i), f"{words} {re.findall(r'[0-9]+', i)[-1]}") for i in q]
def nets_for(W):
    ch = lambda k, *w: [x for q in w for x in ({"p": (f"chambers_psensor_{k+1:02d}", rad_of(W, f"chambers_psensor_{k+1:02d}"), f"the pressure sensor of chamber {k+1}", GLASS), "t": (f"chambers_tsensor_{k+1:02d}", rad_of(W, f"chambers_tsensor_{k+1:02d}"), f"the wall temperature sensor of chamber {k+1}", GLASS), "i": (f"chambers_igniter_{k+1:02d}", rad_of(W, f"chambers_igniter_{k+1:02d}"), f"the igniter of chamber {k+1}", POLY)}[q],)]
    by = lambda i, *w: [{"i": (f"byp_{i}_igniter", (1, 0, 0), f"the igniter of bypass burner {i+1}", GLASS), "f": (f"byp_{i}_flame_sensor", (1, 0, 0), f"the flame sensor of bypass burner {i+1}", GLASS), "h": (f"byp_{i}_harness", (-1, 0, 0), f"the temperature sensors of bypass duct {i+1}", GLASS)}[q] for q in w]
    ax = lambda id, words, mat=CAB, k=0, sg=1: (id, sg * axis_of(W, id, k), words, mat); air = lambda i: (f"lines_air_{i+1}_motor", er(60 * i) - np.array([.35, 0, 0]), f"the motor of air valve {i+1}", CAB)
    A = [(*q, CAB) for q in some(W, r"pumps_h2_sensor_\d", 4, "hydrogen pump sensor")] + [ax("pumps_h2_speed_sensor", "the hydrogen pump speed sensor"), *[(*q, POLY) for q in some(W, r"pumps_h2_turb_sensor_\d", 1, "hydrogen turbine sensor")], ("lines_h2_inlet_sensor", (1, 0, 0), "the hydrogen inlet valve sensor", CAB)] + [air(0), air(1)] + by(0, "h", "i", "f") + by(1, "h", "i") + ch(0, "p", "t", "i") + ch(1, "p", "i")
    B = [(*q, CAB) for q in some(W, r"pumps_circ_sensor_\d", 4, "helium circulator sensor")] + [*[(*q, GLASS) for q in some(W, r"heat_hxa_tap_\d", 2, "exchanger A sensor") + some(W, r"heat_hxb_tap_\d", 1, "exchanger B sensor")], ("lines_fuel_valve_sensor", (1, 0, 0), "the hydrogen main valve sensor", CAB)] + [air(5), air(4)] + by(5, "h", "i") + by(4, "h", "i", "f") + ch(9, "p", "t", "i") + ch(8, "p", "i")
    C = [(*q, CAB) for q in some(W, r"pumps_lox_sensor_\d", 4, "oxygen pump sensor")] + [*[(*q, POLY) for q in some(W, r"pumps_lox_turb_sensor_\d", 1, "oxygen turbine sensor")], ("lines_lox_inlet_sensor", (1, 0, 0), "the oxygen inlet valve sensor", CAB), ("lines_lox_valve_sensor", (0, 0, -1), "the oxygen main valve sensor", CAB), ("lines_trim_motor", er(124), "the motor of the heater's oxygen valve", CAB)] + [air(2), air(3)] + by(2, "h", "i", "f") + by(3, "h", "i", "f") + ch(3, "p", "t", "i") + ch(4, "p", "t", "i") + ch(5, "p", "i")
    return A, B, C
# ================================================================== small tubes for helium and drains
RT, RTI = 3.2, 1.7                                    # tube outside radius and bore radius
RPW = 5.2                                             # power cable outside radius
def tnut(rs, L_=15.0):
    """Union nut on a pipe fitting: it slips over the fitting's barrel and clamps the tube, which starts at x=L_."""
    ro = max(rs + 2.3, 6.8); m = U(both(prism(ngon(ro * 1.06, 6), -4.5, 6), rev([(-4.5, 0), (6, 0), (6, ro * .93), (5, ro * 1.06), (-3.7, ro * 1.06), (-4.5, ro * .93)], 24)), rev([(5.9, 0), (L_, 0), (L_, RT + 1.2), (L_ - 2, RT + 1.8), (9, RT + 2.0), (5.9, ro * .8)], 16)); return cut(m, cyl(rs, -5, 0, 24), cyl(RTI, -1, L_ + 1, 10))
def telbow(rs):
    ro = max(rs + 2.3, 6.8); q = np.linspace(0, 90, 6) * D2R; R = ro * .75; b = np.array([(4, 0, 0)] + [(10 + R * np.sin(t), R * (1 - np.cos(t)), 0) for t in q] + [(10 + R, R + 15, 0)]); m = U(both(prism(ngon(ro * 1.06, 6), -4.5, 6), rev([(-4.5, 0), (6, 0), (6, ro * .93), (5, ro * 1.06), (-3.7, ro * 1.06), (-4.5, ro * .93)], 24)), sweep(b[:-1], RT + 1.9, 0, 12), out(rev([(R - .5, 0), (R + 14, 0), (R + 14, RT + 1.2), (R + 12, RT + 1.8), (R - .5, RT + 1.9)], 12), 10 + R, 0), out(prism(ngon(6.4, 6), R + 4, R + 10), 10 + R, 0)); b[0, 0] = -1
    return cut(m, cyl(rs, -5, 0, 24), sweep(b, RTI, 0, 10))
def vent_tip(): return cut(rev([(0, 0), (16, 0), (16, 7.4), (14.5, 7.4), (4, 4.6), (0, 4.6)], 16), rev([(-1, 0), (17, 0), (17, 6.3), (14, 5.8), (4, RTI), (-1, RTI)], 16))
def port_foot(): return U(rev([(0, 0), (1.6, 0), (1.6, 3.4), (1.2, 3.5), (0, 3.5)][0:1] + [(1.6, 0), (1.6, 3.4), (1.2, 3.5), (0, 3.5)], 12), prism(ngon(6.4, 6), 1.5, 8), rev([(7.9, 0), (15, 0), (15, 3.7), (14.2, 4.4), (7.9, 4.4)], 16))
def marker(r): return tube(r + .55, ap(r, 24), -3, 3, 24)
def accel():
    """Shaking sensor: a small block on a stud, plug on its side."""
    return U(rev([(0, 0), (2, 0), (2, 3.5), (0, 3.5)], 12), cbox((1.9, -7.5, -7.5), (12, 7.5, 7.5), .9), rev([(11.9, 0), (13.2, 0), (13.2, 3.6), (11.9, 4.6)], 6), put(rev([(7, 0), (17, 0), (17, 4.2), (16.2, 5), (12.5, 5), (12, 4.2), (7, 4.2)], 16), aim((7, 0, 0), (0, 1, 0))))
def sniffer():
    """Leak detector: a perforated cap on a stud that lets the gas in, plug on top."""
    h = [put(cyl(1.1, 3, 12, 6), rx(a) @ shift(6 + 3.4 * i) @ aim((0, 0, 0), (0, 1, 0))) for i in range(2) for a in range(15 * i, 360, 45)]; return cut(U(rev([(0, 0), (2.4, 0), (2.4, 3.5), (0, 3.5)], 12), rev([(2.3, 0), (13, 0), (13, 5), (12, 7.6), (3.4, 7.6), (2.3, 6.4)], 20), rev([(12.9, 0), (24, 0), (24, 4.2), (23, 5), (19, 5), (18.6, 5.8), (15, 5.8), (14.6, 4.6), (12.9, 4.6)], 16)), h)
class Pipes:
    """Lays single tubes with the tools of Loom, side by side where they share a way."""
    def __init__(s, R): s.R, s.W = R, R.W; s.k = 0; s.ex = lambda p, d: tuple(np.r_[0, p[1:] / np.linalg.norm(p[1:]) * d])
    def spot(s, part, near=None, h=20.0, prefer=(0, 0, 0)):
        """Flat, free place on a neighbour: frame with +X standing out of it."""
        W = s.W; I = np.flatnonzero(W.FI == [i for i, p in enumerate(W.items) if p["id"] == part][0]) if part in W.by else []
        if not len(I): s.R.log.append(f"no flat place on {part}"); return None
        f, n = W.FP[I], W.FN[I]; sc = np.minimum(W.at(f + n * h), h * .8) + np.minimum(W.at(f + n * (h + 22)), 22) + n @ np.asarray(prefer, float) * 10 - (np.linalg.norm(f - near, axis=1) * .12 if near is not None else 0); i = int(np.argmax(sc)); return aim(f[i], n[i], (1, 0, 0) if abs(n[i][0]) < .8 else (0, 0, 1))
    def ending(s, T):
        W = s.W; rs = T["rs"] or 6.5; c, d = T["c"], T["d"]; ro = max(rs + 2.3, 6.8); u = np.cross(d, [1., 0, 0] if abs(d[0]) < .8 else [0, 0, 1.]); u /= np.linalg.norm(u); w = np.cross(d, u); E = elbow_end(ro); opt = [(W.at(c + d * np.arange(4, 48, 5.)[:, None]).clip(0, 12).min() + 1.0, None)]
        for ph in range(0, 360, 30): y = np.cos(ph * D2R) * u + np.sin(ph * D2R) * w; opt.append((W.at([c + d * 6, c + d * E[0]] + [c + d * E[0] + y * z for z in (E[1] * .5, E[1], E[1] + 14, E[1] + 28)]).clip(0, 12).min(), y))
        for sc, y in sorted(opt, key=lambda q: -q[0])[:7]:
            M = np.eye(4); M[:3, 0], M[:3, 3] = d, c
            if y is None: M[:3, 1], M[:3, 2] = u, w; pr = s.R.pr(("tnut", rs), lambda: tnut(rs), finish="machined"); S = st(c + d * 19, d, 4)
            else: M[:3, 1], M[:3, 2] = y, np.cross(d, y); pr = s.R.pr(("telbow", rs), lambda: telbow(rs), finish="machined"); S = st(c + d * E[0] + y * (E[1] + 4), y, 4)
            m = pr.solid.transform(M[:3, :4])
            if not W.clash(m): return dict(S=S, pr=pr, M=M, m=m, T=T)
        return None
    def lay(s, words, fn, TA, TB, mat=SS, band=None, guide=(), vent=None):
        """Tube from fitting TA to fitting TB (frames from tipframe or our own), or to an open vent."""
        R, W = s.R, s.W; s.k += 1; k = s.k; tid = f"tube_{k:02d}"; A = s.ending(TA); B = s.ending(TB) if TB else None
        if A is None or (TB and B is None): R.log.append(f"tube {words}: no room for a union nut"); s.k -= 1; return
        pts = [A["S"]["p"] + A["S"]["a"] * 8] + [R.free(g, RT + 4) for g in guide]; e = R.free(vent, 14) if vent is not None else B["S"]["p"] + B["S"]["a"] * 8; pts.append(e); Q = pts[0][None]
        for a, b in zip(pts[:-1], pts[1:]):
            p = W.path(a, b, RT, 2.8)
            if p is None: p = W.path(a, b, RT, 1.4)
            if p is None: R.log.append(f"tube {words}: no way"); s.k -= 1; return
            Q = np.vstack([Q, p[1:]])
        Q = np.vstack([A["S"]["p"], Q] + ([B["S"]["p"]] if B else [])); Q = W.relax(Q, RT + 2.8, 40); L_ = arc(Q)[-1]; ids = []
        for E in (A, B):
            if E: i = R.num("union"); q = f"union_{i:03d}"; R.add(q, f"Union nut {i}", f"Joins the small pipe {words} so that it can be taken off.", SS, E["pr"], E["M"], s.ex(E["S"]["p"], 170), [E["T"]["id"]]); W.keep("small_" + q, E["m"]); ids.append("small_" + q)
        C = R.clips(Q, lambda u: RT, 22, L_ - (6 if vent is not None else 16), gap=(80, 125, 180)); S = [A["S"]] + C + ([dict(B["S"], a=-B["S"]["a"])] if B else [st(Q[-1], tang(Q, L_ - 12, 10), 3)]); S = R.fit(S, Q, RT, 1.0); P = R.line(tid, f"Small pipe {k}, {words}", fn, mat, S, RT, ids, s.ex, RTI, 10); R.put_clips(C, "", tid, s.ex)
        if vent is not None: t = P[-1] - P[-2]; M = aim(P[-1], t); m = R.pr("vent", vent_tip, finish="machined"); R.add(f"vent_{k}", f"Vent nozzle {k}", "Lets the leaked gas out into the open, far from everything else.", SS, m, M, s.ex(P[-1], 220), ["small_" + tid]); W.keep(f"small_vent_{k}", m.solid.transform(M[:3, :4]))
        if band:
            for z in (.12, .5, .88):
                z = z * arc(P)[-1]; p, d = on(P, z), tang(P, z, 3.0)
                if min([np.linalg.norm(p - c["p"]) for c in C] + [99]) < 13: continue
                i = R.num("band"); R.add(f"band_{i:03d}", f"Pipe marker {i}", "Coloured band that shows which gas is in the pipe.", band, R.pr(("mark", RT), lambda: marker(RT)), aim(p, d), s.ex(p, 175), ["small_" + tid]); break
        p = P[::2]; X = np.zeros(W.D.shape, np.float32) + 99; W.stamp_(X, P, np.full(len(P), RT).astype(float), 22, HG, *ORG); W.C *= np.where((X > 4) & (X < 14), .6, 1).astype(np.float32); return tid
def plumb(R):
    """Helium lines from the bottles to where helium is needed, and the leak drains of the oxygen pump."""
    W = R.W; T = Pipes(R); O = {}
    def own(F, id, rs): return dict(id=id, c=F[:3, 3], d=F[:3, 0], r=4.4, rs=rs)
    neck = lambda t: own(BP(t, "front") @ shift(LB / 2 + 19 + 13, Y_BOT), f"small_bottle_{1 if t == 120 else 2}_neck", 6.5)
    blk = lambda t, k: own(BP(t, "rear") @ aim((k * (96 + FIT_X), Y_BLK + 13, 0), (k, 0, 0)), f"small_valve_block_{1 if t == 180 else 2}", 5.0)
    sol = lambda t, i: own(BP(t, "rear") @ aim((VX[i], Y_BLK + 13, 21 + FIT_X), (0, 0, 1), (0, 1, 0)), f"small_valve_block_{1 if t == 180 else 2}", 5.0)
    def nb(id, hint):
        try: return R.tipframe(id, hint)
        except KeyError as e: R.log.append(str(e))
    def port(part, words, prefer=(0, 0, 0)):
        M = T.spot(part, h=34.0, prefer=prefer)
        if M is None: return None
        i = R.num("port"); p = R.pr("port", port_foot, finish="machined"); m = p.solid.transform(M[:3, :4]); h = W.clash(m)
        if h: R.log.append(f"port on {part} runs into {h}"); return None
        R.add(f"port_{i}", f"Helium port {i}", f"Lets helium in to push {words}.", SS, p, M, T.ex(M[:3, 3], 110), [part]); W.keep(f"small_port_{i}", m); return own(M @ shift(15.0), f"small_port_{i}", 5.0)
    he = "Carries helium from the bottles."; J = [("from bottle 2 to valve block 1", he, neck(180), blk(180, -1), POLY), ("from bottle 1 to valve block 2", he, neck(120), blk(60, -1), POLY), ("between the two valve blocks", "Lets either bottle feed both valve blocks.", blk(180, 1), blk(60, 1), POLY),
         ("to the casing flushing pipe", "Brings dry helium to flush the back of the casing.", sol(180, 0), nb("cool_purge_1", -et(5) if False else et(175)), POLY), ("to oxygen pump seal, front", "Brings helium that keeps oxygen and hydrogen apart in the pump.", sol(180, 1), nb("pumps_lox_fitting_he", -er(150) + [0, 0, 0]), POLY), ("to oxygen pump seal, rear", "Brings helium that keeps oxygen and hydrogen apart in the pump.", sol(180, 2), nb("pumps_lox_fitting_he2", er(150)), POLY)]
    J += [("to the second flushing pipe", "Brings dry helium to flush the back of the casing.", sol(60, 0), nb("cool_purge_2", -et(5)), POLY)] if False else []
    J += [("to the oxygen main valve", "Brings helium that pushes the oxygen main valve open.", sol(180, 3), port("lines_lox_valve_cylinder", "the oxygen main valve open"), POLY), ("to the hydrogen inlet valve", "Brings helium that turns the hydrogen inlet valve.", sol(60, 0), port("lines_h2_inlet_end_1", "the hydrogen inlet valve round"), POLY), ("to the hydrogen main valve", "Brings helium that pushes the hydrogen main valve open.", sol(60, 1), port("lines_fuel_valve_cylinder", "the hydrogen main valve open"), POLY),
          ("to the oxygen inlet valve", "Brings helium that turns the oxygen inlet valve.", sol(60, 2), port("lines_lox_inlet_end_1", "the oxygen inlet valve round"), POLY), ("to the second flushing pipe", "Brings dry helium to flush the back of the casing.", sol(60, 3), nb("cool_purge_2", -et(355)), POLY)]
    for w, fn, a, b, band in J:
        if a and b: T.lay(w, fn, a, b, SS, band)
    for w, fn, id, h, v, band in (("from the oxygen seal drain", "Leads leaked oxygen outside, well away from the hydrogen drain.", "pumps_lox_fitting_ox", er(180), pol(2560, 628, 206), PTFE), ("from the hydrogen seal drain", "Leads leaked hydrogen outside, well away from the oxygen drain.", "pumps_lox_fitting_h2", er(100), pol(2560, 628, 104), BRZ)):
        a = nb(id, h) if id in W.by else None
        if a: T.lay(w, fn, a, None, SS, band, vent=v)
def own_sensors(R):
    """Shaking sensors and leak detectors on studs; returns their nets for each loom."""
    W = R.W; T = Pipes(R); N = {"A": [], "B": [], "C": []}; q = [("A", "accel", "pumps_h2_bearing_housing", "the hydrogen pump", None), ("C", "accel", "pumps_lox_seal_housing", "the oxygen pump", None), ("B", "accel", "pumps_circ_motor_housing", "the helium circulator", None), ("A", "sniff", "pumps_h2_volute", "the hydrogen pump outlet joint", L.P["H2_PUMP_OUT"]["pos"]), ("B", "sniff", "heat_hxb_shell_front", "the hydrogen joint of exchanger B", L.P["HXB_H2_IN"]["pos"]), ("C", "sniff", "heat_htr_head", "the hydrogen joint of the heater", L.P["HTR_H2_IN"]["pos"])]
    for k, kind, part, words, near in q:
        M = T.spot(part, near, 26.0, prefer=er(np.degrees(np.arctan2(*W.B[[p["id"] for p in W.items].index(part)][[2, 1]]))) if part in W.by else (0, 0, 0))
        if M is None: continue
        i = R.num(kind); pr = R.pr(kind, accel if kind == "accel" else sniffer, finish="machined"); best = None
        for a in (0, 90, 180, 270):
            m = pr.solid.transform((M @ rx(a))[:3, :4]); F = M @ rx(a) @ (aim((7, 17, 0), (0, 1, 0)) if kind == "accel" else shift(24.0)); 
            if W.clash(m): continue
            sc = W.at(F[:3, 3] + F[:3, 0] * np.array([[12.], [30.], [44.]])).clip(0, 25).sum(); best = (sc, M @ rx(a), m, F) if best is None or sc > best[0] else best
        if best is None: R.log.append(f"{kind} on {part} does not fit"); continue
        id = f"{'shake' if kind == 'accel' else 'leak'}_sensor_{i}"; R.add(id, f"{'Shaking' if kind == 'accel' else 'Leak'} sensor {i} on {words}", "Feels how strongly the machine shakes, so that a worn bearing is noticed early." if kind == "accel" else "Notices escaping hydrogen before it can gather.", TI if kind == "accel" else BRZ, pr, best[1], T.ex(best[1][:3, 3], 110), [part]); W.keep("small_" + id, best[2]); N[k].append(("small_" + id, dict(id="small_" + id, c=best[3][:3, 3], d=best[3][:3, 0], r=5., rs=5.5), ("shaking" if kind == "accel" else "leak") + f" sensor {i}", CAB))
    return N
def lay(W, add, pr):
    M_ = Loom(W, add, pr); A, B, C = nets_for(W); N = own_sensors(M_); A += N["A"]; B += N["B"]; C += N["C"]
    def sock(t, bay, k): return BP(t, bay) @ SOCK[k][0] @ shift(12.0)
    def from_box(t, bay, k, box, rc, what="the bundle"):
        F = sock(t, bay, k); big = SOCK[k][1] > 9; T = dict(id=box, c=F[:3, 3], d=F[:3, 0], r=SOCK[k][1], rs=SOCK[k][1] - .1); 
        if big: pp = pr(("plug", 12, rc), lambda: plug(12.4, 15.4, 44.0, rc, 4.0), finish="machined"); m = pp.solid.transform(F[:3, :4]); E = dict(S=st(F[:3, 3] + F[:3, 0] * 49, F[:3, 0], 5), pr=pp, M=F, m=m, T=T)
        else: E = M_.ending(T, rc)
        return E
    def trunk(tag, name, t, bay, box, guide, nets, mats):
        E = from_box(t, bay, "m", box, min(Loom.size(len(nets)), 10.4)); ex = lambda p, d: tuple(np.r_[0, p[1:] / np.linalg.norm(p[1:]) * d]); e = M_.end_part(E, "the main socket of " + name[1], tag, ex); M_.loom(tag, name[0], E["S"], guide, nets, mats, ex=ex); return e
    s0 = lambda t, x, dr=0, dt=0: (lambda p: p + er(t) * dr + et(t) * dt)(L.strut_point(t, x))
    trunk("harness_a", ("Main loom A", "controller A"), 0, "rear", "small_ctrl_a_case", [pol(2440, 600, 8), pol(2530, 590, 15)] + [s0(17, x, 8, 30) for x in (2680, 2850, 3080)] + [pol(3210, 505, 22), pol(3330, 470, 30)], A, [CAB])
    trunk("harness_b", ("Main loom B", "controller B"), 300, "front", "small_ctrl_b_case", [pol(2055, 600, 304.5), pol(2300, 600, 302), pol(2440, 600, 298), pol(2540, 590, 286)] + [s0(283, x, 8, 30) for x in (2680, 2850, 3080)] + [pol(3210, 505, 286), pol(3330, 470, 270)], B, [CAB])
    trunk("harness_c", ("Main loom C", "the valve driver"), 120, "rear", "small_driver_case", [pol(2440, 600, 128), pol(2540, 590, 135)] + [s0(137, x, 8, 30) for x in (2680, 2850, 3080)] + [pol(3210, 505, 134), pol(3330, 470, 120)], C, [SS])
    ex = lambda p, d: tuple(np.r_[0, p[1:] / np.linalg.norm(p[1:]) * d]); pw = "small_power_case"
    for i, k in enumerate("abd"):
        id = f"pumps_circ_terminal_{i+1}_stud"
        if id not in W.by: continue
        try: EB = M_.ending(M_.tipframe(id, axis_of(W, id)), RPW)
        except KeyError as e_: M_.log.append(str(e_)); continue
        EA = from_box(240, "front", k, pw, RPW)
        if EA and EB: M_.direct(f"power_cable_{i+1}", f"Power cable {i+1} to the helium circulator", "Feeds one of the three windings of the circulator motor.", ("the power unit", f"motor terminal {i+1}"), EA, EB, RPW, CAB, ex, [pol(2440, 600, 232 + 5 * i)])
    plumb(M_)
    for i, (k, box, t, bay, k2, nm, g) in enumerate((("e", "ctrl_b", 300, "front", "d", "controller B", []), ("g", "driver", 120, "rear", "d", "the valve driver", [pol(2055, 585, 214), pol(2055, 585, 150)]), ("h", "ctrl_a", 0, "rear", "e", "controller A", [pol(2055, 590, 270), pol(2055, 590, 330)]))):
        EA, EB = from_box(240, "front", k, pw, 3.2), from_box(t, bay, k2, f"small_{box}_case", 3.2)
        if EA and EB: M_.direct(f"power_cable_{i+4}", f"Power cable {i+4} to {nm}", f"Brings electric power to {nm}.", ("the power unit", nm), EA, EB, 3.2, CAB, ex, g)
    return M_

# ================================================================== building
def build(looms=True):
    P = []; S = {}
    def pr(key, f, **k):
        if key not in S: S[key] = Proto(f(), **k)
        return S[key]
    def add(id, name, fn, mat, proto, M=None, ex=(0, 0, 0), to=()): P.append(Part("small_" + id, name, G, fn, mat, proto, None if M is None else np.asarray(M, float), tuple(float(q) for q in ex), list(to))); return P[-1]
    fr = rx
    def box_(key, name, fn, t, bay, chas, lidk, mat=ANO, lmat=ANO, plates=((1, -52),)):
        B = BP(t, bay); e = lambda d: tuple(d * er(t)); add(f"{key}_tray", f"{name} tray", "Holds the box above the casing bar and leaves room for cooling air under it.", TI, pr("tray", tray, finish="machined"), B, e(150), ["cool_case_cage"])
        for i, (sx, sz) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            A = B @ shift(sx * EAR[0], Y_TRAY + T_TRAY, sz * EAR[1]) @ CY; add(f"{key}_mount_{i+1}", f"{name} rubber mount {i+1}", "Keeps engine shaking away from the electronics.", CAB, pr("mount", mount), A, e(190), [f"small_{key}_tray", f"small_{key}_case"]); add(f"{key}_mount_bolt_{i+1}", f"{name} mount bolt {i+1}", "Holds the box down through its rubber mount.", FAST, pr("mbolt", mount_bolt), A @ shift(H_MNT + 4), e(330), [f"small_{key}_case"])
        add(f"{key}_case", f"{name} housing", fn, mat, pr(chas[0], chas[1], finish="machined"), B, e(240), [f"small_{key}_mount_1"])
        for k in range(2): add(f"{key}_board_{k+1}", f"{name} circuit board {k+1}", "Carries the electronic parts that read the sensors and give the orders.", POLY, pr(f"board{k}", lambda: board(k)), B, e(280 + 40 * k), [f"small_{key}_case" if k == 0 else f"small_{key}_board_1"])
        add(f"{key}_lid", f"{name} lid", "Closes the box and sheds its heat through the fins.", lmat, pr(lidk[0], lidk[1], finish="machined"), B, e(400), [f"small_{key}_case"])
    used = "mab"; ctrl = ("ctrl", lambda: chassis([SOCK[k] for k in "mab"] + [SOCK[k] for k in "cdefghij"], caps=[SOCK[k] for k in "cfgj"]))
    box_("ctrl_a", "Engine controller A", "One of two computers that watch every sensor and command every valve.", 0, "rear", ctrl, ("lid", lid)); box_("ctrl_b", "Engine controller B", "The second computer, ready to take over at once if the first one fails.", 300, "front", ctrl, ("lid", lid))
    box_("power", "Power unit", "Turns the supplied electric power into the voltages that the engine needs.", 240, "front", ("power", lambda: chassis([SOCK[k] for k in "mabcdefghij"], caps=[SOCK[k] for k in "cf"])), ("lidl", lambda: lid(long=True, nf=8, H=11)), ALI, ALI)
    box_("driver", "Valve driver", "Sends strong current to the valve motors when a controller asks for it.", 120, "rear", ("driver", lambda: chassis([SOCK[k] for k in "mabcdefghij"], caps=[SOCK[k] for k in "cfgj"])), ("lidl", None), ANO, ALI)
    for j, (t, nm) in enumerate(((120, "upper"), (180, "middle"))):
        B = BP(t, "front"); e = lambda d: tuple(d * er(t)); q = f"bottle_{j+1}"; A = B @ shift(0, Y_BOT)
        add(q + "_cradle", f"Helium bottle {j+1} cradle", "Carries the bottle on the casing bar.", TI, pr("cradle", cradle, finish="machined"), B, e(130), ["cool_case_cage"]); add(q, f"Helium bottle {j+1}", "Stores helium under pressure for flushing and for moving small valves.", CFRP, pr("bottle", bottle_wrap), A, e(260), [f"small_{q}_cradle"])
        add(q + "_neck", f"Helium bottle {j+1} neck", "Metal end of the bottle, where the pipe is screwed on.", SS, pr("neck", lambda: bottle_boss(True), finish="machined"), A @ shift(LB / 2 + 19), tuple(np.array(e(260)) + [90, 0, 0]), [f"small_{q}"]); add(q + "_end", f"Helium bottle {j+1} end plug", "Closes the other end of the bottle.", SS, pr("endp", lambda: bottle_boss(False), finish="machined"), A @ shift(-LB / 2 - 19) @ np.diag([-1., -1, 1, 1]), tuple(np.array(e(260)) + [-90, 0, 0]), [f"small_{q}"])
        for i, x in enumerate((-58, 58)): add(f"{q}_strap_{i+1}", f"Helium bottle {j+1} strap {i+1}", "Holds the bottle down in its cradle.", SS, pr("strap", strap), A @ shift(x), e(380), [f"small_{q}", f"small_{q}_cradle"])
    for j, t in enumerate((180, 60)):
        B = BP(t, "rear"); add(f"valve_block_{j+1}", f"Helium valve block {j+1}", "Shares helium from the bottles out to the places that need it.", ALI, pr("vblock", valve_block, finish="machined"), B, tuple(140 * er(t)), ["cool_case_cage"])
        for i, x in enumerate(VX): add(f"solenoid_{4*j+i+1}", f"Helium valve {4*j+i+1}", "Opens or shuts one helium line when current flows through its coil.", ANO if i % 2 else BRZ, pr("sol", solenoid, finish="machined"), B @ shift(x, Y_BLK + H_BLK + 2) @ CY, tuple(240 * er(t)), [f"small_valve_block_{j+1}"])
    for j, (k, t, bay, x) in enumerate((("ctrl_a", 0, "rear", -10.25), ("ctrl_b", 300, "front", -10.25), ("power", 240, "front", 10.25), ("driver", 120, "rear", -10.25))): add(f"plate_{j+1}", f"Data plate {j+1}", "Identifies the box it is fixed to; left blank on this display.", SS, pr("plate", lambda: plate(34.0, 16.0), finish="brushed"), BP(t, bay) @ aim((x, Y_BOX + BOX_H / 2 - 1, -BOX_W / 2), (0, 0, -1), (1, 0, 0)), tuple(300 * er(t)), [f"small_{k}_case"])
    if looms:
        W = World()
        for p in P: W.keep(p.id, p.proto.solid.transform(p.M[:3, :4]))
        R = lay(W, add, pr)
        R.log.say(str(R.n)); json.dump(list(R.log), open(f"{SCR}/not_laid.json", "w"), indent=1)
    return P

# ================================================================== reasons for visitors
def why():
    """Reasons in plain words. Every dimension is read from the variables above."""
    A = lambda o, frm, on, bench="": dict(order=o, arrives_from=frm, seats_on=on, bench=bench); O = "outward"; CG = ["cool_case_cage"]
    def e(match, purpose, fits, why_, rej, mat, dim, cond, asm): return dict(match=match, purpose=purpose, how_it_fits=fits, why_this_design=why_, rejected=[dict(option=a, why_not=b) for a, b in rej], material_why=mat, dimensions=dim, conditions_wanted=cond, assembly=asm)
    box = dict(length_mm=BOX_L, width_mm=BOX_W, height_mm=BOX_H + LID_H, wall_mm=WALL); alu = "Aluminium spreads the heat of the electronics well and weighs little."; ss = "Stainless steel does not rust and bends without cracking."; flex = "It is flexible and is laid in place last, after everything it is clipped to."
    return {
     "box_tray": e(r"^small_(ctrl_[ab]|power|driver)_tray$", "Carries one electronics box above a bar of the cooler casing.", "Its feet stand on the two rails of the bar and are clamped against their sides. Without it the box would lie on the hatches and could not be cooled from below.", "The feet stand only on the bar, so no hatch carries any load. Openings in the plate save weight and let air through.", [("Bolting the box straight to a hatch", "The hatch must come off to reach the cooler, and the box would have to be unplugged first.")], "Titanium is stiff for its weight and conducts little heat from the casing into the box.", dict(plate_mm=T_TRAY, height_above_bar_mm=Y_TRAY - R_RAIL, count=4), ["load"], A(1, O, CG, "electronics box")),
     "rubber_mount": e(r"^small_.*_mount_\d$", "Keeps the shaking of the engine away from the circuit boards.", "Four stand between each box and its tray. Without them the solder joints on the boards would crack.", "The narrow waist lets the rubber give in every direction.", [("Bolting the box down hard", "All the shaking would reach the electronics.")], "Silicone rubber stays soft in the cold and does not harden when warm.", dict(height_mm=H_MNT, bore_mm=5.4, count=16), ["load"], A(2, O, ["box_tray"], "electronics box")),
     "mount_bolt": e(r"^small_.*_mount_bolt_\d$", "Holds a box down on its rubber mounts.", "It passes through an ear of the box and the rubber into the tray. Without it the box would lift off.", "One bolt in the middle of each mount can be reached from outside with a straight tool.", [("Clips instead of bolts", "They could shake open.")], "Fastener steel keeps its grip under constant shaking.", dict(diameter_mm=5.0, count=16), ["load"], A(5, O, ["box_case"], "electronics box")),
     "box_case": e(r"^small_(ctrl_[ab]|power|driver)_case$", "Protects the electronics that run the engine and carries all their round sockets.", "It stands on four rubber mounts, and every cable bundle ends at one of its sockets. Without it the boards would be open to water, dust and shaking.", "Two controllers sit far apart on the casing, so one blow or one leak cannot stop both. The box is one milled piece, which leaves no seam that could let in water.", [("One controller", "A single fault would stop the engine."), ("Both controllers side by side", "One accident could damage both.")], alu, dict(box, sockets=len(SOCK), count=4), ["temperature"], A(3, O, ["rubber_mount"], "electronics box")),
     "circuit_board": e(r"^small_.*_board_\d$", "Carries the electronic parts that read the sensors and drive the valves.", "Two boards stand above each other on legs inside each box. Without a gap between them the parts would touch and overheat.", "Two small boards are stiffer than one large one, so they shake less.", [("One large board", "It would bend more and need a wider box, which would cover the hatches.")], "This plastic insulates well and stands heat.", dict(boards_per_box=2), ["temperature"], A(4, O, ["box_case"], "electronics box")),
     "box_lid": e(r"^small_.*_lid$", "Closes a box and gives its heat away to the air.", "It lies on the walls of the box and is screwed to posts in the corners. Without it water could get in and the electronics would run too hot.", "The fins multiply the surface that touches the air.", [("A small fan", "It could stop, and in very thin air it would do nothing.")], alu, dict(height_mm=LID_H, count=4), ["temperature"], A(6, O, ["box_case"], "electronics box")),
     "data_plate": e(r"^small_plate_\d$", "Identifies a box on the finished engine.", "It is riveted to the side wall between two ribs. Without it two boxes that look alike could be mixed up.", "A thin metal plate survives cleaning; a sticker would not. Ours is left blank because this is a display.", [("A printed sticker", "It would peel off when it gets cold and hot again and again.")], ss, dict(thickness_mm=.9), [], A(7, O, ["box_case"], "electronics box")),
     "helium_bottle": e(r"^small_bottle_\d$", "Stores helium for flushing and for moving small valves when nothing else runs.", "It lies in two saddles and is held by two straps. Without this store the seal of the oxygen pump could not be flushed before the start.", "A round bottle with domed ends spreads the pressure evenly. Two small ones fit on the narrow casing bars; one large one would not.", [("One large bottle", "It would stick out too far and cover the hatches."), ("Using only helium from the loop", "The loop is not running before the start, when flushing is needed most.")], "Carbon fibre wound round the bottle carries the pressure for little weight.", dict(outer_diameter_mm=2 * RB_, wall_mm=TB, length_mm=LB + 38, count=2), ["pressure"], A(9, O, ["bottle_cradle"], "helium bottle")),
     "bottle_end": e(r"^small_bottle_\d_(neck|end)$", "Closes one end of a helium bottle; the neck also carries the pipe.", "Its collar sits inside the wound shell. If it came loose the bottle would empty at once.", "A metal end gives the pipe a proper thread, which fibre cannot do.", [("A thread cut into the fibre", "The fibres would be cut and the thread would leak.")], ss, dict(bore_mm=5.0, count=4), ["pressure"], A(8, "along x", ["helium_bottle"], "helium bottle")),
     "bottle_cradle": e(r"^small_bottle_\d_cradle$", "Holds a helium bottle on a bar of the casing.", "Its feet stand on the two rails of the bar and its saddles fit the bottle. Without it the bottle would roll on the casing.", "The saddles reach round almost half of the bottle, so the straps only have to hold it down.", [("Welding lugs to the bottle", "The heat would damage the fibre.")], "Titanium is stiff and light.", dict(saddles=2, count=2), ["load"], A(8, O, CG)),
     "bottle_strap": e(r"^small_bottle_\d_strap_\d$", "Presses a helium bottle into its cradle.", "It goes over the bottle and is screwed down on both sides. Without it the bottle would jump out when the engine shakes.", "A wide thin band presses gently and does not dent the shell.", [("A thin wire", "It would cut into the fibre.")], ss, dict(width_mm=14.0, thickness_mm=1.4, count=4), ["load"], A(10, O, ["helium_bottle"])),
     "valve_block": e(r"^small_valve_block_\d$", "Shares the helium out to several small pipes.", "It sits on a casing bar, with a bottle pipe at one end, the link pipe at the other and four outlets at the side. Without it every outlet would need its own bottle.", "All passages are drilled in one block, which saves many joints that could leak. The two blocks are linked, so either bottle can feed both.", [("Separate valves joined by pipes", "Each valve would add two more joints that could leak.")], alu, dict(main_bore_mm=5.2, outlet_bore_mm=4.0, outlets=len(VX), count=2), ["pressure"], A(11, O, CG)),
     "helium_valve": e(r"^small_solenoid_\d$", "Opens or shuts one helium line.", "It is screwed on to a round seat of the valve block. If it stuck, one place in the engine would get no helium.", "A coil pulls a small plunger, so one wire is enough to work it. The ribs shed the heat of the coil.", [("A motor-driven valve", "It would be slower and larger for such a small flow.")], "Bronze and black aluminium are used in turn, so that neighbours are easy to tell apart.", dict(count=2 * len(VX)), ["pressure"], A(12, O, ["valve_block"])),
     "cable_trunk": e(r"^small_harness_[abc]_trunk_\d+$", "Carries the wires of many sensors and valves together in one round bundle.", "It starts at a large plug on a box, runs back along a thrust strut and gets thinner after every branch. If it were cut, the other bundles would keep the rest of the engine working.", "Three bundles take three different ways round the engine. " + flex, [("One bundle for everything", "A single leak or fire could cut every wire."), ("A separate cable for each sensor", "Dozens of loose cables would need far more clips.")], "A rubber or metal-braided cover protects the wires from rubbing and from heat.", dict(largest_diameter_mm=2 * Loom.SIZES[-1], smallest_diameter_mm=2 * Loom.SIZES[0]), ["temperature"], A(30, O, ["loop_clip", "strut_clamp"])),
     "branch_out": e(r"^small_harness_[abc]_boot_\d+$", "Lets single cables leave the bundle without a sharp bend.", "Bundle and branches sit in round sockets in its ends. Without it the wires would fan out loosely and rub through.", f"The branches leave at {ANG:.0f} degrees, so no wire is bent sharply. It is moulded round the finished bundle.", [("Splitting the bundle with tape", "Tape lets go when it gets warm.")], "Rubber or tough orange plastic seals the wires against water.", dict(branch_angle_deg=ANG, socket_depth_mm=SOCKD), ["temperature"], A(31, O, ["cable_trunk"])),
     "cable_tie": e(r"^small_tie_\d+$", "Keeps a cable bundle tight and round.", "It goes round the bundle between two clips. Without it the bundle would open and rub on metal.", "Many narrow ties hold better than a few wide ones and leave the bundle flexible.", [("Plastic ties", "They turn brittle in the cold and soften near hot parts.")], "Glass-fibre cord stands heat and does not cut into the cover.", dict(width_mm=4.0, spacing_mm=78.0), [], A(33, O, ["cable_trunk"])),
     "sensor_cable": e(r"^small_cable_\d+$", "Joins one sensor, igniter or motor to a cable bundle.", "One end sits in a branch-out and the other in a plug. If it broke, the controllers would lose that one signal and use a neighbouring sensor instead.", "It bends in wide curves and hangs a little between clips, so shaking and growing metal cannot pull it tight. " + flex, [("A tight straight cable", "It would tear when hot parts grow.")], "Black rubber is used in cool places, glass-fibre or orange plastic near hot parts.", dict(outer_diameter_mm=2 * Loom.SIZES[0]), ["temperature"], A(32, O, ["branch_out", "loop_clip"])),
     "power_cable": e(r"^small_power_cable_\d+$", "Carries strong current to the motor that moves the helium, or feeds another box.", "It runs from a socket of the power unit to its user. Without it the user would stand still.", "Heavy current gets its own thick cables, away from the thin signal wires, so that it does not disturb them. " + flex, [("Sharing a bundle with the sensors", "The strong current would disturb weak signals.")], "Thick rubber insulates and stays flexible.", dict(outer_diameter_mm=2 * RPW), ["temperature"], A(32, O, ["box_case"])),
     "cable_plug": e(r"^small_plug_\d+$", "Connects a cable so that it can be unplugged by hand.", "Its ring slips over the end of the socket and its face rests on the socket. Without a locking ring it would shake loose.", "The ribs give fingers a grip. Where there is no room behind it, the plug is bent by a quarter turn.", [("Soldering the cable to the sensor", "A broken sensor could not be changed without cutting the cable.")], ss, dict(ring_overlap_mm=4.0), [], A(29, "along its own axis", ["sensor"])),
     "loop_clip": e(r"^small_clip_\d+$", "Holds a cable or a small pipe at a safe distance from the metal.", "Its post stands on a flat place of the engine or its clamp grips a thrust strut. Without clips close together, cables and pipes would shake until they break.", f"The posts come in {len(POST)} heights, so a line can pass over ribs and flanges in smooth curves.", [("Tying the lines to the nearest pipe", "The pipe moves when it gets hot and would wear them through.")], "Thin stainless steel bends round the line; the strut clamps are aluminium, so that they do not scratch the carbon fibre.", dict(band_width_mm=WC, band_thickness_mm=CL, spacing_mm=125.0), ["load"], A(28, O, ["neighbour"])),
     "small_tube": e(r"^small_tube_\d+$", "Carries helium to one place, or leads a small leak safely outside.", "A union nut holds each end. If a joint leaked, a valve would not move or a seal would not be flushed.", "The tube is bent in wide curves with no corners. Oxygen and hydrogen leaks go outside through two separate pipes on two sides of the engine.", [("One shared drain for both leaks", "Leaked oxygen and hydrogen could meet in the pipe and burn."), ("Hoses", "Helium slowly leaks through rubber.")], ss, dict(outer_diameter_mm=2 * RT, bore_mm=2 * RTI, wall_mm=RT - RTI), ["pressure"], A(26, O, ["union_nut", "loop_clip"])),
     "union_nut": e(r"^small_union_\d+$", "Joins a small pipe to a fitting so that it can be taken off again.", "It slips over the fitting and presses the pipe against it. If it were loose, helium would escape.", "A nut on the pipe can be undone with a normal tool without turning the pipe.", [("Welding the pipe on", "The valve or pump could then not be taken out.")], ss, dict(bore_mm=2 * RTI), ["pressure"], A(25, "along its own axis", ["fitting"])),
     "pipe_marker": e(r"^small_band_\d+$", "Shows by its colour which gas is inside a pipe.", "It is pushed over the pipe between two clips. Without it a pipe could be joined to the wrong fitting.", "A plain coloured band can be read from every side. Orange stands for helium, white for the oxygen drain and bronze for the hydrogen drain.", [("Painting the pipe", "Paint flakes off cold metal.")], "The colour goes right through the material, so it cannot wear off.", dict(width_mm=6.0), [], A(27, O, ["small_tube"])),
     "vent_nozzle": e(r"^small_vent_\d+$", "Lets a small leak out into the open air.", "It is pushed on to the end of a drain pipe. Without its wide mouth, ice could close the end of the pipe.", "The mouth widens, so the gas slows down and spreads.", [("A plain cut pipe end", "Frost would close it sooner.")], ss, dict(count=2), ["pressure"], A(27, O, ["small_tube"])),
     "helium_port": e(r"^small_port_\d+$", "Lets helium into the drive of a main valve.", "It stands on a flat wall of the valve drive, and a small pipe is screwed to it. Without it the valve could not be pushed open.", "A small screwed fitting can be changed without opening the valve.", [("A flanged joint", "It would be larger than the pipe needs.")], ss, dict(foot_diameter_mm=7.0), ["pressure"], A(24, O, ["valve drive"])),
     "shake_sensor": e(r"^small_shake_sensor_\d$", "Feels how strongly a pump shakes.", "It stands on a stud on the bearing part of the pump. Without it a worn bearing would only be noticed when it fails.", "It sits close to a bearing, because the shaking is strongest and clearest there.", [("Listening from one place for all pumps", "One could not tell which pump was shaking.")], "Titanium is stiff and light, so the sensor itself does not change the shaking.", dict(count=3), ["temperature"], A(24, O, ["pump"])),
     "leak_sensor": e(r"^small_leak_sensor_\d$", "Notices escaping hydrogen near a joint.", "It stands on a stud close to a hydrogen flange, and gas enters through small holes. Without it hydrogen could gather unseen.", "It is placed right beside the joint, before the gas has spread.", [("One sensor for the whole engine", "The moving air would thin the gas before it is noticed.")], "Bronze gives no sparks when it is struck.", dict(count=3), ["temperature"], A(24, O, ["joint"])),
    }
if __name__ == "__main__":
    os.makedirs(f"{ENG}/src/why", exist_ok=True); json.dump(why(), open(f"{ENG}/src/why/small.json", "w"), indent=1)
