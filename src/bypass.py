"""Module bypass: six ducts carrying spare cold-side air to small ramjet-style burners around the rocket chambers.
Everything is modelled once for the duct at t=0 and placed with rx(60k). Section angle a: 0 = away from the engine axis, 90 = towards growing t.
Two local frames: F (front, axis at r=478) and A (aft, axis at r=540)."""
import numpy as np
from cad import *
from common import Part
import layout as L

G = "Bypass burners"; N = 72
N718, N625, SS, TI = "Nickel alloy (Inconel 718)", "Nickel alloy (Inconel 625)", "Stainless steel 321", "Titanium 6Al-4V"
FAST, GOLD, SILVER, SLEEVE = "Steel A286 (fasteners)", "Gold-coated foil blanket", "Silver-faced foil blanket", "Glass-fibre sleeve"
X0, XN0, XJ, XE = L.XB, 2602.0, 3106.0, 3556.0        # port plane, start of the neck, V-band joint, burner/nozzle joint
RI, RO = 65.0, 67.0
STUB = (3150.0, 632.0)                                  # layout port BYPFUEL_k: x, r
T_LINER, D_HOLE, D_SPRAY, T_VANE, NBEL, HBEL, N_NOZB = 1.2, 4.6, 1.6, 3.2, 7, 6.2, 20      # sheet, holes, vane thickness, bellows folds, nozzle screws
PHI = np.arange(N) * 2 * np.pi / N

# ---------- helpers
def cy(x): return float(L.byp_center(x)) - L.R_BYP0
def nrm(x):
    """Unit normal (in the x-y plane) of the duct centre line at x."""
    s = np.clip((x - 2800) / 300, 0, 1); d = (L.R_BYP1 - L.R_BYP0) / 300 * 6 * s * (1 - s); return np.array([-d, 1, 0]) / np.hypot(1, d)
def on(x, r, a):
    """Point and outward direction on the swan neck (frame F)."""
    d = np.cos(a * D2R) * nrm(x) + np.sin(a * D2R) * np.array([0, 0, 1.]); return np.array([x, cy(x), 0]) + r * d, d
def sect(x, r, n): a = np.arange(n) * 2 * np.pi / n; return np.array([x, cy(x), 0]) + np.outer(np.cos(a) * r, nrm(x)) + np.outer(np.sin(a) * r, [0, 0, 1.])
def neck_pipe(xs, ro, ri=None, n=48): return skin([sect(x, r, n) for x, r in zip(xs, ro)], False, None if ri is None else [sect(x, ri, n) for x in xs])
def stations(x0, x1, step, feats, base):
    """Outside profile: feats = [(x, half width, height)] -> ribs and weld beads. base = radius or function of x."""
    b = base if callable(base) else (lambda x: base); S = {round(float(x), 3): 0.0 for x in np.linspace(x0, x1, max(2, int((x1 - x0) / step) + 1))}
    for x, w, h in feats:
        for k in [k for k in S if abs(k - x) < w + 1.0 and k not in (x0, x1)]: del S[k]
        S.update({x - w: 0.0, x - w * .62: h, x + w * .62: h, x + w: 0.0})
    xs = sorted(S); return np.array(xs), np.array([b(x) + S[x] for x in xs])
def at(p, d, m, up=None): return put(m, aim(p, d, up))
def rad(x, r, a): return np.array([x, r * np.cos(a * D2R), r * np.sin(a * D2R)])
def radial(m, x, r, a): return at(rad(x, r, a), er(a), m, (1, 0, 0))
def poly_r(r, n, a): """Radius of an n-sided polygon (corner radius r) in direction a (radians)."""; w = 2 * np.pi / n; return r * np.cos(w / 2) / np.cos((a % w) - w / 2)
def plug(r=6.5, h=5.0, hexr=5.0): """Sensor boss with a hexagon plug in it."""; return U(rev([(-3, 0), (h, 0), (h, r), (h - 1, r + .3), (-3, r + 1.6)], 16), prism(ngon(hexr, 6), h - .5, h + 4), cyl(hexr * .5, h, h + 6, 12))
def pclip(p, d, t, foot, r=2.6):
    """P-clip: loop round a small tube at p (tube direction t), foot plate at distance foot below it along -d, with a screw."""
    t = np.array(t, float) / np.linalg.norm(t); s = np.cross(d, t); M = np.eye(4); M[:3, 0] = d; M[:3, 1] = s; M[:3, 2] = np.cross(d, s); M[:3, 3] = p
    q = U(put(cyl(r + 1.2, -3.2, 3.2, 14), aim((0, 0, 0), (0, 0, 1))), box((-foot, r - .2, -3.2), (.4, r + 1.2, 3.2)), box((-foot, r - .2, -3.2), (-foot + 1.6, r + 12, 3.2)), move(cyl(2.8, -foot + 1.2, -foot + 4.0, 6), 0, r + 7.5, 0)); return put(q, M)
def quilt(xs, inner, nin, base, amp, cells_a, cells_x, n=144, flat=None):
    """Quilted blanket: pillows between stitched lines, thin hems at both ends and at the panel joints (splits), laced at 0 and 180. Returns one half; the other is the same piece turned by 180 degrees."""
    splits = (0, 90, 180, 270)
    a = np.arange(n) * 2 * np.pi / n; x0, x1 = xs[0], xs[-1]; O, I = [], []
    for x in xs:
        u = (x - x0) / (x1 - x0); px = abs(np.sin(np.pi * u * cells_x)) ** .55; pa = np.abs(np.sin(a * cells_a / 2)) ** .55; h = base + amp * px * pa
        e = min(x - x0, x1 - x); h = np.where(e < 5, base, h) if e < 5 else h
        for s in splits: w = np.abs((np.degrees(a) - s + 180) % 360 - 180); h = np.where(w < 1.6, 1.0, np.where(w < 6.5, base + .3, h))
        if flat: w = np.abs((np.degrees(a) + 90) % 180 - 90); h = 1.8 + (h - 1.8) * np.clip((w - flat) / 8, 0, 1)
        ri = poly_r(inner(x), nin, a); c = np.stack([np.zeros(n), np.cos(a), np.sin(a)], 1); I.append(np.array([x, 0, 0]) + c * ri[:, None]); O.append(np.array([x, 0, 0]) + c * (ri + h)[:, None])
    m = skin(O, False, I); ex = []
    for xe, s in ((x0 + 2.5, 1), (x1 - 2.5, -1)):          # stitches along both hems
        r = inner(xe) + base; ex += [put(box((-1.6, -.5, -1.1), (1.6, .55, 1.1)), shift(xe) @ rx(k * 360 / 60) @ shift(0, r)) for k in range(60) if not any(abs((k * 6 - s + 180) % 360 - 180) < 5 for s in splits)]
    k = max(3, int((x1 - x0) / 15)); xh = np.linspace(x0 + 7, x1 - 7, k); Z = []
    for i, x in enumerate(xh):                             # lacing buttons and zig-zag wire
        r = inner(x) + base
        for sg in (-4.6, 4.6, 175.4, 184.6): ex.append(radial(rev([(-1, 0), (2.6, 0), (2.6, 2.6), (1.7, 2.6), (1.5, 1.5), (-1, 1.5)], 10), x, r, sg))
        Z.append(rad(x, r + 3.29, (4.6 if i % 2 else -4.6)))
        Z.append(rad(x, r + 3.29, (-4.6 if i % 2 else 4.6)))
    lace = sweep(np.array(Z), .7, 0, 6)
    half = lambda a0: rev([(x0 - 9, 0), (x1 + 9, 0), (x1 + 9, 130), (x0 - 9, 130)], 72, 180, a0)
    return biggest(U(both(U(m, ex), half(0)), lace))

# ---------- front: flange, seal, bellows
def front_flange():
    m = rev([(X0, RI), (X0 + 14, 62.5), (2598, 62.5), (2598, 64), (2520, 64), (2519, 65), (2522, 65), (2522, 67.4), (2517, 68), (2513, 69.5), (2510, 71.8), (2510, 87), (2509, L.BYP_FL), (2501, L.BYP_FL), (X0, 87)], N)
    c = [put(cyl(4.3, X0 - 1, 2512, 14), rx(15 + 30 * k) @ shift(0, L.BYP_BC)) for k in range(12)]
    c += [put(cyl(7.0, X0 - 1, 2512, 20), rx(30 * k) @ shift(0, L.BYP_FL + 3.6)) for k in range(12) if k not in (3, 7, 11)]
    c.append(tube(72.6, 68.6, X0 - 1, X0 + 3, N)); m = cut(m, c); t = []
    for a in (90, 210, 330):                                # guide pins: they carry the duct's weight past the bellows and slide in lugs on the neck
        s = U(rod(3.0, 2508, 2628, 1.0, 12), both(prism(ngon(5.6, 6), 2510, 2514.5), cyl(5.4, 2510, 2514.5, 24)), tube(4.6, 2.5, 2594, 2598, 16)); t.append(put(s, rx(a) @ shift(0, 82)))
    return U(m, t)
def seal(): a = np.radians(np.linspace(40, 320, 11)); o = np.stack([X0 + 1.5 + 1.5 * np.cos(a + np.pi / 2), 70.6 + 1.9 * np.sin(a + np.pi / 2)], 1); i = np.stack([X0 + 1.5 + 1.05 * np.cos(a + np.pi / 2), 70.6 + 1.4 * np.sin(a + np.pi / 2)], 1); return rev(np.vstack([o, i[::-1]]), 48)

# ---------- swan neck
RIBS = [2822, 2862, 2902, 2942, 2982, 3022, 3062]
def lips(): return U(rev([(3096, 66), (XJ, 66), (XJ, 77), (3103, 77), (3098.5, 69), (3096, 67)], N), rev([(XJ, 66), (3116, 66), (3116, 67.5), (3113.5, 69), (3109, 77), (XJ, 77)], N))
def neck():
    f = [(x, 3.0, 5.0) for x in RIBS] + [(2612, 3.6, 2.4), (2800, 2.0, 1.0), (3088, 2.0, 1.0)]
    xs, ro = stations(XN0, XJ, 15, f, RO); m = neck_pipe(xs, ro)
    lip = move(rev([(3096, 66), (XJ, 66), (XJ, 77), (3103, 77), (3098.5, 69), (3096, 66.8)], N), 0, cy(3106)); ex = [cut(lip, move(cyl(RI + .5, 3090, 3110, 48), 0, cy(3106)))]
    for a in (90, 210, 330): ex.append(cut(put(hull([box((2606, -7, -7), (2616, -6, 7)), box((2607, -6, -11), (2615, -5, 11)), put(cyl(6.5, 2607, 2615, 20), shift(0, 7.5))]), rx(a) @ shift(0, 74.5)), put(cyl(3.7, 2600, 2620, 14), rx(a) @ shift(0, 82)), cyl(RI + 1, 2600, 2620, 48)))
    for a in (128, 308): ex.append(sweep([on(x, RO + .1, a)[0] for x in np.linspace(2801, 3087, 24)], 1.25, 0, 6))          # lengthwise welds
    ex.append(sweep([on(x, RO + .1, 128)[0] for x in (2618, 2700, 2799)], .5, 0, 6))
    for x, a in ((2842, 62), (2922, 62), (3042, 62), (2882, 180), (3002, 298)): p, d = on(x, RO, a); ex.append(at(p, d, plug(), (1, 0, 0)))
    for A0, Q in ((142, [(2836, 69), (2836, 74), (2842, 79), (2862, 79.5), (2902, 79.5), (2942, 79.5), (2982, 79.5), (3022, 79.5), (3044, 79), (3050, 74), (3050, 69)]), (222, [(2836, 69), (2836, 74), (2842, 79), (2862, 79.5), (2902, 79.5), (2922, 79), (2928, 74), (2928, 69)])):   # pressure-sensing tubes on P-clips
        ex.append(sweep(smooth([on(x, q, A0)[0] for x, q in Q], 9), 2.5, 0, 8))
        for x in (Q[0][0], Q[-1][0]): p, d = on(x, RO, A0); ex.append(at(p, d, U(rev([(-2, 0), (2.5, 0), (2.5, 5.5), (-2, 7.5)], 14), prism(ngon(5, 6), 2, 6.5)), (1, 0, 0)))
        for x in [x for x, q in Q if x in RIBS][::2]: p, d = on(x, 79.5, A0); ex.append(pclip(p, d, np.cross(nrm(x), [0, 0, 1.]) * np.sign(np.cross(nrm(x), [0, 0, 1.])[0]), 79.5 - 71.8, 2.5))
    p, d = on(3042, RO, 8); ex.append(at(p, d, cut(hull([cbox((-3, -14, -4), (1, 14, 4), .8), put(cyl(8, -4, 4, 24), aim((11, 0, 0), (0, 0, 1)))]), put(cyl(4.2, -9, 9, 16), aim((11, 0, 0), (0, 0, 1)))), (0, 0, 1)))    # lifting lug
    p, d = on(2882, RO, 0); ex.append(at(p, d, U(cbox((-3, -13, -9), (1.6, 13, 9), .6), [move(cyl(1.6, 1, 2.6, 8), 0, y, z) for y in (-10.5, 10.5) for z in (-6.5, 6.5)]), (0, 0, 1)))   # name plate pad
    return U(cut(U(m, ex), neck_pipe(np.r_[XN0 - 1, xs[1:-1], XJ + 1], np.full(len(xs), RI))), vanes())
def vanes():
    xs = np.linspace(2816, 3084, 19); V = []
    for o in (-23., 23.):
        R = []
        for i, x in enumerate(xs):
            u = i / (len(xs) - 1); t = T_VANE / 2 * min(1, .25 + 4 * u, .15 + 3 * (1 - u)); c, d = on(x, 0, 0); R.append(np.array([c + d * (o + s * t) + np.array([0, 0, z]) for s, z in ((-1, -70), (1, -70), (1, 70), (-1, 70))]))
        V.append(skin(R))
    for x in (2850, 3050):                                   # streamlined ties between the two vanes
        for z in (-26, 26): p, d = on(x, -23.5, 0); V.append(at(p + np.array([0, 0, z]), d, prism(np.stack([(airfoil(34, .16, 0, 9) - [17, 0])[:, 1], (airfoil(34, .16, 0, 9) - [17, 0])[:, 0]], 1), 0, 47), (1, 0, 0)))
    xb = np.linspace(2806, 3094, 25); return biggest(both(U(V), neck_pipe(xb, np.full(25, RI + 1.0))))
def vband():
    """Half of the V-band; the other half is the same piece turned by 180 degrees. Each carries one screw and one plain hole."""
    r = 69.0; b = rev([(3096.5, r), (3115.5, r), (3115.5, 76), (3112, 80.5), (3100, 80.5), (3096.5, 76)], N, 180); b = cut(b, box((3090, 60, -9), (3120, 90, 2)), box((3090, -90, -9), (3120, -60, 2)))
    def lug(y): s = 1 if y > 0 else -1; return hull([box((3098, min(s * 72, s * 77), 2), (3114, max(s * 72, s * 77), 13)), at((XJ, s * 83, 0), (0, 0, 1), cyl(6.0, 2, 10, 20)), box((3099, min(s * 74, s * 78), 13), (3113, max(s * 74, s * 78), 20))])
    out = [put(cbox((3096, 77, -2.5), (3101, 82.5, 2.5), .4), rx(a)) for a in (60, 120)] + [put(cbox((3099, 80, -8), (3113, 81.6, 8), .4), rx(90))]
    b = U(b, lug(1), lug(-1), out); b = cut(b, at((XJ, -83, 0), (0, 0, 1), U(cyl(3.3, 0, 6, 16), cyl(3.0, 5.9, 30, 16))), lips(), cyl(RO + .4, 3090, 3120, N))
    return U(b, at((XJ, 83, 0), (0, 0, -1), U(rod(3, -9, 19, .6, 16), cut(cyl(4.9, -14.5, -9.5, 20), prism(ngon(2.6, 6), -15, -11.5)), prism(ngon(4.9, 12), -10, -9))))
# ---------- burner casing (frame A)
CAS = [(XJ, 65.0), (3120, 65.5), (3140, 66.8), (3160, 69.6), (3180, 74.0), (3200, 79.4), (3206, 81.0), (3214, 84.0), (XE, 84.0)]; WALL = 2.5
def cas_ri(x): return float(np.interp(x, *np.array(CAS).T))
def cas_ro(x): return cas_ri(x) + WALL
A_BAR = [30, 90, 150, 210, 270, 330]; X_BAR = 3214.0; R_BOSS = 91.0
IGN, SEN = (3340.0, 40.0), (3340.0, -40.0)
CRIBS = [3316, 3364, 3400, 3436, 3472, 3508]
def heat_burn(p):
    x = p[:, 0]; return np.interp(x, [3106, 3220, 3262, 3300, 3345, 3385, 3420, 3470, 3520, 3560], [300, 380, 520, 600, 690, 750, 800, 860, 780, 660]) + 25 * np.sin(np.arctan2(p[:, 2], p[:, 1]) * 2 + 1)
X_S1, X_S2, X_S3, X_S4 = 3206.0, 3226.0, 3252.0, 3550.0    # stack loaded from the rear: spray rim | flame-holder rim | liner | nozzle
def bar(tip=9.0):
    """One fuel spray bar standing on +X (r from the duct axis) with cross-stream holes."""
    m = rev([(tip - 4, 0), (83, 0), (83, 4.4), (tip - 4, 4.4)], 16); fair = prism(np.stack([(airfoil(20, .42, 0, 9) - [7.5, 0])[:, 1], (airfoil(20, .42, 0, 9) - [7.5, 0])[:, 0]], 1), tip - 4, 80.0); return U(m, fair)
def bar_cut(): return U(cyl(2.4, 22, 90, 12), [at((r, 0, 0), (0, 1, 0), cyl(D_SPRAY / 2, -9, 9, 8)) for r in (28, 37, 46, 55, 64, 73)])
def spray(drill=True):
    hub = rev([(X_BAR - 14, 0), (X_BAR + 22, 0), (X_BAR + 12, 6), (X_BAR + 2, 9), (X_BAR - 7, 7.5), (X_BAR - 12, 4)], 24); up = (1, 0, 0)
    f = lambda m: [at((X_BAR, 0, 0), er(a), m, up) for a in A_BAR]; m = both(U(hub, f(bar()), rev([(X_S1, 81), (X_S2, 81), (X_S2, 84), (X_S1, 84)], N), [at((X_BAR, 0, 0), er(a), rev([(74, 0), (83, 0), (83, 8), (81, 7.4), (74, 4)], 16), up) for a in A_BAR]), cyl(84, 3190, 3260, N)); return cut(m, f(bar_cut()))
def casing():
    f = [(x, 3.4, 5.5) for x in CRIBS] + [(3228, 2.0, 1.0), (3540, 2.2, 1.0)]; xs, ro = stations(3116, XE, 1000, f, cas_ro); ex_x = np.array([x for x, _ in CAS if 3116 < x < XE] + list(np.linspace(3232, 3300, 5))); xs = np.concatenate([xs, ex_x]); ro = np.concatenate([ro, [cas_ro(x) for x in ex_x]]); o = np.argsort(xs); xs, ro = xs[o], ro[o]
    prof = [(XJ, 65)] + [q for q in CAS[1:-2]] + [(3206, 84), (XE, 84), (XE, 96.2), (XE - .8, 97), (XE - 4.4, 97), (XE - 5.2, 96.2), (XE - 6.5, 88.5), (XE - 10, 86.5)] + [(x, r) for x, r in zip(xs[::-1], ro[::-1]) if x < XE - 10] + [(3113.5, 69), (3109, 77), (XJ, 77)]
    m = rev(prof, N); ex = []
    for a in A_BAR: ex.append(radial(rev([(-3, 0), (R_BOSS - 86, 0), (R_BOSS - 86, 7.6), (R_BOSS - 87, 8.2), (-3, 10.5)], 20), X_BAR, 86, a))
    for (x, a) in (IGN, SEN): ex.append(radial(cut(rev([(-3, 0), (7, 0), (7, 12), (6, 13), (-3, 15.5)], 24), []), x, 86, a))
    for x, a in ((3382, 78), (3454, 78), (3490, -20), (3418, -100), (3250, 65)): ex.append(radial(plug(5.5, 4, 4.4), x, 86, a))
    ex.append(radial(U(rev([(-3, 0), (3, 0), (3, 7), (-3, 9)], 16), prism(ngon(6.2, 6), 2.5, 8), cyl(3.4, 8, 15, 12), torp := tube(4.2, 1.8, 13, 15, 12)), 3490, 86, 180))       # drain fitting
    ex += [sweep([rad(x, 86.6, a) for x in q], 1.3, 0, 6) for a in (105, 285) for q in ((3230, 3250, 3269), (3301, 3420, 3548))]
    ex += [at(rad(3530, 86, a), er(a), cut(hull([box((-2, -8, -2.5), (1, 8, 2.5)), at((8, 0, 0), (0, 0, 1), cyl(5, -2.5, 2.5, 16))]), at((8, 0, 0), (0, 0, 1), cyl(2.6, -5, 5, 12))), (0, 0, 1)) for a in (0, 60, 300)]
    for A0, x0, x1, cl in ((118, 3328, 3526, (3364, 3436, 3508)), (242, 3382, 3490, (3400, 3472))):          # pressure-sensing tubes on the burner
        ex.append(sweep(smooth([rad(x0, 88, A0), rad(x0, 93, A0), rad(x0 + 7, 98.6, A0), rad(x0 + 24, 99.2, A0), rad(.5 * (x0 + x1), 99.2, A0), rad(x1 - 24, 99.2, A0), rad(x1 - 7, 98.6, A0), rad(x1, 93, A0), rad(x1, 88, A0)], 10), 2.5, 0, 8))
        for x in (x0, x1): ex.append(radial(U(rev([(-2, 0), (3, 0), (3, 5.5), (-2, 7.5)], 14), prism(ngon(5, 6), 2.5, 7)), x, 86, A0))
        for x in cl: ex.append(pclip(rad(x, 99.2, A0), er(A0), (1, 0, 0), 99.2 - 91.6, 2.5))
    ex.append(radial(U(cbox((-3, -11, -17), (3.4, 11, 17), .8), [move(cyl(2.4, 3, 5, 6), 0, y, z) for y in (-7.5, 7.5) for z in (-13.5, 0, 13.5)]), 3418, 86, 90))          # inspection cover
    m = U(m, ex); c = [put(cyl(2.2, XE - 8, XE + 1, 10), rx(9 + 18 * k) @ shift(0, 92.4)) for k in range(20)] + [put(cyl(8, XE - 5.1, XE + 1, 18), rx(18 * k) @ shift(0, 101.3)) for k in range(20)]
    c += [radial(cyl(5.4, -8, 9, 20), *(x, 86, a)) for x, a in (IGN, SEN)]; c.append(radial(cyl(1.8, -6, 20, 12), 3490, 86, 180)); c += [radial(cyl(2.4, -5, 8, 12), X_BAR, 86, a) for a in A_BAR]; return cut(m, c, cyl(84, X_S1, XE + 1, N))

# ---------- inside the burner
def gutter():
    """V-gutters: sheet folded into a V with the point into the wind; two rings joined by six arms."""
    def v(w, l=18., t=1.5): return [(0, 0), (l, w), (l, w - t * 1.25), (t * 2.4, 0), (l, -w + t * 1.25), (l, -w)]
    x = 3234.0; R = [rev([(x + p, r + q) for p, q in v(w)], n) for r, w, n in ((58., 8.5, 60), (30., 7., 36))]; A = []
    for a in range(0, 360, 60): q = np.array(v(7.0, 17.)); A.append(at((x + .5, 0, 0), er(a), prism(np.stack([q[:, 1], q[:, 0]], 1), 27, 90), (1, 0, 0)))
    rim = [rev([(X_S2, 81), (X_S3, 81), (X_S3, 84), (X_S2, 84)], N)]; clear = rev([(3230, 0), (X_S3 + 3, 0), (X_S3 + 3, 81), (3230, 81)], N)
    return biggest(both(U(both(U(R, A), rev([(3225, 0), (X_S3, 0), (X_S3, 81.5), (3225, 81.5)], N)), rim), cyl(84, 3200, X_S3, N)))
NW, NH = 9, 20                                          # waves, holes per row
def liner():
    x0, x1 = 3262.0, 3540.0; s = np.linspace(0, NW, NW * 5 + 1); x = x0 + (x1 - x0) * s / NW; r = 79.2 + 1.6 * (1 - np.cos(2 * np.pi * s)) * .5; t = T_LINER
    out = [(X_S3, 84), (3257, 84), (3260, 80.4)] + [(a, b + t) for a, b in zip(x, r)] + [(3542, 80.4), (3545, 84), (X_S4, 84)]; inn = [(X_S4, 79.2)] + [(a, b) for a, b in zip(x[::-1], r[::-1])] + [(X_S3, 79.2)]; m = rev(out + inn, N); c = []
    for i in range(NW): c += [radial(cyl(D_HOLE / 2, -4, 5, 8), x0 + (x1 - x0) * (i + .5) / NW, 80.5, (k + .5 * (i % 2) + .25) * 360 / NH) for k in range(NH)]
    c += [put(box((3245, 81.6, -4), (3258, 90, 4)), rx(a)) for a in range(5, 360, 30)] + [put(box((3541, 81.6, -4), (3552, 90, 4)), rx(a)) for a in range(5, 360, 30)]
    c += [radial(cyl(7.0, -14, 5, 20), x, 86, a) for x, a in (IGN, SEN)]; return cut(m, c)
def manifold():
    a = np.radians(np.linspace(-156, 156, 53)); R = 98.5; w = 5.2 + 2.0 * np.cos(a / 2) ** 2; path = np.stack([np.full(len(a), X_BAR), R * np.cos(a), R * np.sin(a)], 1); y = STUB[1] - L.R_BYP1; o, i = [], []
    ring_o, ring_i = sweep(path, w, 0, 14), sweep(path[1:-1], w[1:-1] - 1.8, 0, 14)
    fp = np.vstack([[STUB[0], y, 0], smooth([(3158, y, 0), (3166, y, 0), (3186, y + 3, 0), (3203, R - .5, 0), (X_BAR, R, 0)], 7)]); o = [ring_o, sweep(fp, 7.6, 0, 20), rev([(STUB[0], 0), (STUB[0] + 8, 0), (STUB[0] + 8, 8), (STUB[0], 8)], 20).translate((0, y, 0)), move(both(prism(ngon(11.4, 6), 3158, 3168), rev([(3158, 0), (3168, 0), (3168, 9.6), (3167, 10.6), (3159, 10.6), (3158, 9.6)], 24)), 0, y, 0)]
    cap = at((3176, y + 1.5, 0), (0, 0, 1), U(cyl(6, 0, 14, 16), prism(ngon(7.6, 6), 12, 20), cone(6.4, 5, 20, 22, 16))); o.append(cap); i = [ring_i, sweep(np.vstack([[STUB[0] - 1, y, 0], fp[1:]]), 6.0, 0, 16), at((3176, y + 1.5, 0), (0, 0, 1), cyl(3.5, 0, 15, 12))]
    for b in A_BAR: o.append(radial(rev([(R_BOSS, 0), (R, 0), (R, 4.4), (R_BOSS + 3, 4.8), (R_BOSS + 2, 6.8), (R_BOSS, 6.8)], 16), X_BAR, 0, b)); i.append(radial(cyl(2.4, R_BOSS - 1, R, 12), X_BAR, 0, b))
    return cut(U(o), i)

# ---------- plugs with their leads
def lead(pts, end, r=2.0): P = smooth(pts, 5); return P, sweep(P, r, 0, 8)
def igniter():
    x, a = IGN; b = 93.0; m = [radial(rev([(-13, 0), (0, 0), (0, 4.9), (-9, 4.9), (-9, 3.4), (-13, 3.0)], 16), x, b, a), radial(U(cyl(11, 0, 3, 24), prism(ngon(8.4, 6), 2.5, 9), rev([(8, 0), (24, 0), (24, 5.5), (21, 6.5), (12, 6.5), (11, 5.5), (8, 5.5)], 18), [move(cyl(1.7, 2, 5, 6), 0, 8.9 * np.cos(q), 8.9 * np.sin(q)) for q in np.arange(4) * np.pi / 2 + .78]), x, b, a)]
    P, s = lead([rad(x, b + 22, a), rad(x, b + 28, a), rad(x + 12, b + 29, a + 3), rad(x + 42, 101, a + 9), rad(3400, 99, a + 11), rad(3436, 99, a + 11), rad(3480, 99, a + 11), rad(3512, 99, a + 11)], None, 2.6); m.append(s)
    for xc in (3400, 3436, 3472): p = rad(xc, 99, a + 11); m.append(pclip(p, er(a + 11), (1, 0, 0), 7.0, 2.6))
    m.append(put(U(rod(6, 3508, 3528, .8, 18), prism(ngon(7.4, 6), 3511, 3516)), rx(a + 11) @ shift(0, 99))); return m
def sensor():
    x, a = SEN; b = 93.0; m = [radial(rev([(-12, 3), (-12, 4.9), (0, 4.9), (0, 0), (-4, 0), (-4, 3)], 16), x, b, a), radial(U(cyl(11, 0, 3, 24), rev([(3, 0), (30, 0), (30, 6), (28, 7), (18, 7), (18, 9), (15, 9), (15, 7), (12, 7), (12, 9), (9, 9), (9, 7), (3, 7)], 20), [move(cyl(1.7, 2, 5, 6), 0, 8.9 * np.cos(q), 8.9 * np.sin(q)) for q in np.arange(4) * np.pi / 2 + .78]), x, b, a)]
    c = a - 30; P, s = lead([rad(x, b + 28, a), rad(x, b + 33, a), rad(x + 9, b + 31, a - 7), rad(x + 34, 104, a - 24), rad(3400, 98.4, c), rad(3436, 98.4, c), rad(3476, 98.4, c)], None, 2.0); m.append(s)
    for xc in (3400, 3436): m.append(pclip(rad(xc, 98.4, c), er(c), (1, 0, 0), 6.4, 2.0))
    m.append(put(U(rod(5.4, 3466, 3492, .8, 18), prism(ngon(6.8, 6), 3470, 3475)), rx(c) @ shift(0, 98.4))); m.append(put(cbox((3469, 90, -3), (3475, 96, 3), .5), rx(c))); return m
def harness():
    a = -52.0; r = 78.5; Q = [2806, 2822, 2862, 2902, 2942, 2982, 3022, 3062, 3080]; P = [on(x, r, a)[0] for x in Q]; m = [sweep(smooth(P, 9), 2.4, 0, 8)]
    for x in (2822, 2902, 2982, 3062): p, d = on(x, r, a); t = np.cross(nrm(x), [0, 0, 1.]); m.append(pclip(p, d, t * np.sign(t[0]), r - 72.0, 2.4))
    p, d = on(2806, r, a); m.append(at(p, (-1, 0, 0), U(rod(6.4, -4, 22, .8, 20), prism(ngon(8, 6), 1, 6), tube(7.6, 3, 14, 18, 20))))
    for x, b in ((2848, -20.), (2928, -92.), (3008, -24.), (3048, -90.)):          # branches down to thermocouple tips on the skin
        q = [on(x, r, a)[0], on(x + 5, r, a + (b - a) * .3)[0], on(x + 8, r - 3, a + (b - a) * .75)[0], on(x + 10, 73.5, b)[0]]; m.append(sweep(smooth(q, 7), 1.5, 0, 6)); p, d = on(x + 10, RO - .5, b); m.append(at(p, d, U(cyl(4.4, 0, 3, 12), prism(ngon(3.9, 6), 2, 8)), (1, 0, 0)))
    return m

# ---------- nozzle
def smst(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)
NOZ_X = [XE, XE + 6, XE + 20, 3594, 3612, 3630, 3650, 3672, 3696, 3716, 3733]
NOZ_H = [84.0, 83.5, 78.0, 66.0, 56.0, 52.0, 52.5, 53.5, 54.5, 55.0, 55.0]; NOZ_W = [84.0, 83.5, 79.5, 71.5, 65.0, 64.0, 69.0, 76.0, 83.5, 88.5, 92.0]
def nsec(x, off):
    """Nozzle section: round at the burner, a curved letter-box at the exit that follows the crown of chambers; rings lean progressively into the slanted exit."""
    h, w = np.interp(x, NOZ_X, NOZ_H) + off, np.interp(x, NOZ_X, NOZ_W) + off; k = smst((x - 3576) / (3733 - 3576)); p = 2 + 2.0 * k; c, s = np.cos(PHI), np.sin(PHI)
    y, z = h * np.sign(c) * np.abs(c) ** (2 / p), w * np.sign(s) * np.abs(s) ** (2 / p); b = k / L.R_BYP1
    if b > 1e-7: y, z = (1 / b + y) * np.cos(b * z) - 1 / b, (1 / b + y) * np.sin(b * z)
    return np.stack([x - .40 * k * y, y, z], 1)
def nozzle():
    from scipy.interpolate import PchipInterpolator as Pc
    global NOZ_X, NOZ_H, NOZ_W
    if len(NOZ_X) < 20: q = np.linspace(XE, 3733, 26); NOZ_H, NOZ_W, NOZ_X = list(Pc(NOZ_X, NOZ_H)(q)), list(Pc(NOZ_X, NOZ_W)(q)), list(q)
    f = [(3588, 2.4, 4.0), (3612, 2.4, 5.0), (3638, 3.0, 7.0), (3664, 2.4, 5.0), (3690, 2.4, 5.0), (3714, 2.4, 5.0)]; xs, off = stations(XE, 3733, 8.5, f, 2.8); off[-1] = 5.4; off = np.where(xs > 3727.5, 5.4, off)
    m = skin([nsec(x, o) for x, o in zip(xs, off)], False, [nsec(x, 0) for x in xs]); fl = cut(rev([(XE, 83.8), (XE + 8, 83), (XE + 8, 86), (XE + 6.4, 88), (XE + 5, 96.2), (XE + 4.2, 97), (XE + .8, 97), (XE, 96.2)], N), [put(cyl(8, XE - 1, XE + 6, 18), rx(18 * k) @ shift(0, 101.3)) for k in range(20)])
    fl = cut(fl, skin([nsec(x, 0) for x in xs[:8]])); b = U(cyl(1.9, -9.5, .1, 8), tube(4.2, 1, 0, .8, 12), prism(ngon(3.3, 12), .7, 4.4)); sc = [put(b, rx(9 + 18 * k) @ shift(XE + 4.95, 92.4)) for k in range(20)]; ex = [sweep([nsec(x, 2.7)[j] for x in np.linspace(3570, 3724, 24)], 1.2, 0, 6) for j in (12, 60)]
    for j in (6, 0, 66, 30, 36, 42):                        # lengthwise stiffeners on the two broad faces
        q = np.linspace(3604, 3727, 14); lo, hi = np.array([nsec(x, 1.4)[j] for x in q]), np.array([nsec(x, 2.8 + 5.0 * min(1, .1 + i / 3))[j] for i, x in enumerate(q)]); w = np.array([0, 0, 1.4]); ex.append(skin(np.stack([lo - w, hi - w * .6, hi + w * .6, lo + w], 1)))
    return U(m, fl, sc, ex)
def heat_noz(p): x = p[:, 0] + .40 * p[:, 1] * smst((p[:, 0] - 3576) / 157); return np.interp(x, [3556, 3580, 3600, 3615, 3632, 3650, 3672, 3700, 3735], [660, 670, 720, 790, 880, 830, 760, 680, 590])

# ---------- support clamp
RC, X_PAD = cas_ro(3280), L.X_TR1
def clamp():
    """Support clamp: lower saddle with its bracket, and the upper strap with its two screws."""
    x0, x1, r = 3272.0, 3298.0, RC; pr = [(x0, r), (x1, r), (x1, r + 3), (x1 - 2, r + 7), (x1 - 6, r + 7), (x1 - 8, r + 3.4), (x0 + 8, r + 3.4), (x0 + 6, r + 7), (x0 + 2, r + 7), (x0, r + 3)]; Y = 432.5 - L.R_BYP1
    ear = lambda s: [hull([box((x0 + 1, min(s * 2, s * 12), z * r if z > 0 else z * r - 4), (x1 - 1, max(s * 2, s * 12), z * r + 4 if z > 0 else z * r)), at((3285, 0, z * 98), (0, s, 0), cyl(8.5, 2, 9.5, 24)), box((x0 + 3, min(s * 9, s * 22), z * (r + 1) if z > 0 else z * (r + 1) - 2), (x1 - 3, max(s * 9, s * 22), z * (r + 1) + 2 if z > 0 else z * (r + 1)))]) for z in (-1, 1)]
    core = cyl(r, 3240, 3320, N); lo = cut(rev(pr, N, 180, 90), box((3260, -2, -120), (3310, 9, 120))); up = cut(rev(pr, N, 180, -90), box((3260, -9, -120), (3310, 2, 120)))
    pl = hull([cbox((X_PAD, Y - 6.3, -25), (X_PAD + 8.5, Y + 10, 25), .8), cbox((X_PAD, Y - 3, -29), (X_PAD + 8.5, Y + 13, 29), .8)])
    web = [hull([box((3264, Y - 5, z - t), (3268, Y + 11, z + t)), box((3288, -r - 5, z - t), (3297, -r + 6, z + t)), box((3264, -r - 4, z - t), (3270, -r + 3, z + t))]) for z, t in ((0, 2.6), (-26.5, 2.4), (26.5, 2.4))]; arch = both(tube(r + 9, r, 3264, 3297, N), box((3260, -120, -29), (3300, -60, 29)))
    lo = cut(U(lo, ear(-1), pl, web, arch), core, [at((3285, 0, z * 98), (0, 1, 0), U(cyl(3.4, -5, 2, 16), cyl(3.0, -40, -4.9, 16))) for z in (-1, 1)], [at((X_PAD + 8.5, Y, z), (1, 0, 0), cyl(8.6, 0, 60, 24)) for z in (-14, 14)], [at((X_PAD, Y, z), (1, 0, 0), cyl(4.3, -1, 14, 14)) for z in (-14, 14)])
    up = U(cut(U(up, ear(1), [at((3285, 90, 0), (0, 0, 1), cbox((-5, -5, -9), (5, 4, 9), .8))]), core, [put(cyl(2.6, 3270, 3300, 12), shift(0, 90)) ] if False else core), [at((3285, 0, z * 98), (0, -1, 0), U(rod(3, -12, 16, .6, 16), prism(ngon(5.4, 6), -14, -9.4), tube(6.2, 2, -9.6, -8.6, 18))) for z in (-1, 1)])
    return biggest(lo), biggest(up)
def parts0():
    """All shapes of duct 0 (built once). Loose lead assemblies are trimmed to the casing they stand on."""
    nk, cs, (cl, cu) = neck(), casing(), clamp(); near = lambda c, w, L0, x0, x1: np.unique(np.round(np.r_[x0, x0 + 2.5, x0 + 5, c, x1 - 5, x1 - 2.5, x1], 3))
    gb = quilt(near(np.linspace(2636, 2786, 36), 0, 0, 2631, 2791), lambda x: RO, 48, 1.8, 4.6, 16, 5); gb = cut(gb, [sweep([(x, 67.1 * np.cos(q * D2R), 67.1 * np.sin(q * D2R)) for x in (2618, 2700, 2799)], 1.0, 0, 6) for q in (128, 308)])
    sb = quilt(near(np.r_[np.linspace(3128, 3190, 19), 3140, 3160, 3180], 0, 0, 3123, 3195), cas_ro, N, 1.8, 4.2, 18, 3, flat=52)
    ig = biggest(cut(U(igniter()), cs)); se = biggest(cut(U(sensor()), cs)); ha = biggest(cut(U(harness()), nk)); T = lambda x, t: (lambda p: np.interp(p[:, 0], x, t))
    return {k: Proto(v, heat=h, finish=f) for k, v, h, f in [
        ("flange", front_flange(), None, "machined"), ("seal", seal(), None, "polished"), ("bellows", bellows(RI, 2522, XN0, NBEL, HBEL, .8, 48), None, ""), ("neck", nk, None, ""), ("vband", vband(), None, "polished"),
        ("casing", cs, heat_burn, ""), ("manifold", manifold(), None, ""), ("spray", spray(), None, "machined"), ("gutter", gutter(), T([3234, 3252], [620, 960]), ""), ("liner", liner(), T([3256, 3330, 3420, 3550], [520, 700, 820, 960]), ""),
        ("igniter", ig, None, "machined"), ("sensor", se, None, "machined"), ("nozzle", nozzle(), heat_noz, ""), ("gold", gb, None, ""), ("silver", sb, None, ""), ("clamp", cl, None, "machined"), ("strap", cu, None, "machined"), ("harness", ha, None, ""),
        ("bolt8", bolt(8, 24, "cap", False), None, ""), ("boltc", bolt(8, 22.5, "cap", False), None, "")]}
S = [  # key, frame, own turn, id, name, material, function, explode (along x, outward, sideways), touches
 ("flange", 0, 0, "flange", "front flange", N718, "Bolts the duct to the air cooler and carries the smooth sleeve that shields the flexible section.", (-60, 260, 0), ["seal", "bellows"]),
 ("seal", 0, 0, "seal", "front seal ring", N718, "A springy metal ring that stops air leaking out of the front joint.", (-110, 260, 0), ["flange"]),
 ("bellows", 0, 0, "bellows", "flexible section", N625, "Folds like an accordion so the duct can grow when it gets hot without pushing on the cooler.", (0, 260, 0), ["flange", "neck"]),
 ("neck", 0, 0, "neck", "curved duct", N625, "Carries spare air past the pumps and swings it outward; two curved plates inside keep the flow even.", (60, 260, 0), ["bellows", "casing", "vband_1"]),
 ("gold", 0, 0, "gold_blanket_1", "gold insulation blanket, first half", GOLD, "Half of a quilted wrap that keeps the heat of the air away from the machinery beside it.", (60, 260, 120), ["neck", "gold_blanket_2"]),
 ("gold", 0, 180, "gold_blanket_2", "gold insulation blanket, second half", GOLD, "Half of a quilted wrap that keeps the heat of the air away from the machinery beside it.", (60, 260, -120), ["neck"]),
 ("harness", 0, 0, "harness", "temperature sensor harness", SLEEVE, "Gathers the wires from the temperature sensors on the curved duct.", (60, 330, -80), ["neck"]),
 ("vband", 1, 0, "joint_clamp_1", "joint clamp, first half", SS, "Pulls the duct and the burner together so that the joint can be opened with two screws.", (110, 260, 110), ["neck", "casing"]),
 ("vband", 1, 180, "joint_clamp_2", "joint clamp, second half", SS, "Pulls the duct and the burner together so that the joint can be opened with two screws.", (110, 260, -110), ["neck", "casing"]),
 ("casing", 1, 0, "casing", "burner casing", N718, "The strong outer wall of the burner, where air slows down and fuel is mixed in and burned.", (190, 260, 0), ["neck", "support", "spray_bars", "liner", "flame_holder", "nozzle"]),
 ("silver", 1, 0, "silver_blanket_1", "silver insulation blanket, first half", SILVER, "Half of a quilted wrap that shields the nearby fuel gas ring from the burner entry.", (190, 260, 120), ["casing", "silver_blanket_2"]),
 ("silver", 1, 180, "silver_blanket_2", "silver insulation blanket, second half", SILVER, "Half of a quilted wrap that shields the nearby fuel gas ring from the burner entry.", (190, 260, -120), ["casing"]),
 ("manifold", 1, 0, "fuel_ring", "fuel ring", SS, "Shares hydrogen fuel between the six spray bars.", (150, 400, 0), ["casing"]),
 ("spray", 1, 0, "spray_bars", "fuel spray bars", N625, "Six hollow bars that spray hydrogen sideways into the air through small holes.", (290, 260, 0), ["casing", "flame_holder"]),
 ("gutter", 1, 0, "flame_holder", "flame holder", N718, "V-shaped rings that make sheltered air pockets where the flame can stay alight.", (350, 260, 0), ["casing", "liner"]),
 ("liner", 1, 0, "liner", "burner liner", N625, "A thin wavy inner wall full of holes that keeps the outer wall cool and softens the noise of the flame.", (440, 260, 0), ["casing"]),
 ("igniter", 1, 0, "igniter", "igniter", SS, "Makes the spark that lights the burner.", (190, 400, 90), ["casing"]),
 ("sensor", 1, 0, "flame_sensor", "flame sensor", "Bronze", "Looks into the burner through a small tube to confirm that the flame is alight.", (190, 400, -90), ["casing"]),
 ("nozzle", 1, 0, "nozzle", "burner nozzle", N625, "Squeezes and then widens the hot gas so that it leaves fast and pushes the engine forward.", (700, 260, 0), ["casing"]),
 ("clamp", 1, 0, "support", "burner support bracket", TI, "Holds the burner to the thrust ring so that its push reaches the engine frame.", (190, 120, 0), ["casing", "support_strap"]),
 ("strap", 1, 0, "support_strap", "burner support strap", TI, "Closes the support bracket over the top of the burner.", (190, 400, 0), ["casing"])]
def build():
    P, P0 = [], parts0(); FR = [shift(0, L.R_BYP0), shift(0, L.R_BYP1)]
    bf, bb = bolts_at(X0 + 10, L.BYP_BC, 12, 15), [shift(X_PAD + 8.5, 432.5 - L.R_BYP1, z) for z in (-14, 14)]
    for k in range(6):
        R = rx(60 * k); d = f"byp_{k}_"; ex = lambda e: tuple(float(v) for v in e[0] * np.array([1, 0, 0]) + e[1] * er(60 * k) + e[2] * et(60 * k))
        for key, fr, turn, i, nm, mat, fn, e, to in S: P.append(Part(d + i, f"Bypass {k + 1} {nm}", G, fn, mat, P0[key], R @ FR[fr] @ rx(turn), ex(e), [d + q.replace("vband", "joint_clamp") for q in to]))
        P += [Part(f"{d}bolt_{j + 1:02d}", f"Bypass {k + 1} front flange bolt {j + 1}", G, "Clamps the front flange of the duct to the air cooler.", FAST, P0["bolt8"], R @ FR[0] @ M, ex((10, 260, 0)), [d + "flange"]) for j, M in enumerate(bf)]
        P += [Part(f"{d}support_bolt_{j + 1}", f"Bypass {k + 1} support bolt {j + 1}", G, "Fastens the burner support bracket to the thrust ring.", FAST, P0["boltc"], R @ FR[1] @ M, ex((290, 80, 0)), [d + "support", "thrust_ring"]) for j, M in enumerate(bb)]
    return P

def why():
    """Reasons for each kind of part (written to src/why/bypass.json). Directions: 'local' = the duct's own frame: x to the rear, y away from the engine axis, z sideways."""
    J = lambda a, b: [{"option": a, "why_not": b}]
    def e(ids, purpose, fits, design, rej, mat, dims, want, order, frm, seats, bench): return dict(match=rf"^byp_\d_{ids}$", purpose=purpose, how_it_fits=fits, why_this_design=design, rejected=rej, material_why=mat, dimensions=dims, conditions_wanted=want, assembly=dict(order=order, arrives_from=frm, seats_on=seats, bench=bench))
    B, D, E = "bypass burner", "bypass duct", ""
    return {
     "casing": e("casing", "Holds the pressure around the flame and carries every burner part.", "Clamped to the curved duct in front and screwed to the nozzle behind. Without it nothing around the flame has a wall or a support.", "The front widens gently so the air slows before it meets the fuel. The rear is a plain straight bore so that the inner parts can slide in one after another. Ring ribs stiffen the thin wall.", J("A step inside to locate the liner", "The first version had one, and the flame holder and spray bars could then no longer slide in from the rear."), "This nickel alloy stays strong when hot.", dict(wall_mm=WALL, bore_mm=2 * 84.0, front_bore_mm=2 * RI, ribs=len(CRIBS)), ["pressure", "temperature", "load"], 1, "bench", [], B),
     "spray_bars": e("spray_bars", "Spreads hydrogen evenly across the air stream.", "Its rim sits against a shoulder in the casing and its six bars line up with six holes from the fuel ring. Without it the fuel would stay near the wall.", "Bars reach into the stream because air at the centre would otherwise get no fuel. The holes face sideways so each jet crosses the air.", J("Bars pushed in from outside through the casing", "In one piece with a centre body they could not be put in; as separate bars they would add six joints that could leak to the outside."), "The nickel alloy tolerates hot air on the outside and cool hydrogen inside.", dict(bars=len(A_BAR), hole_mm=D_SPRAY, holes=len(A_BAR) * 12, passage_mm=4.8, rim_length_mm=X_S2 - X_S1), ["temperature", "pressure"], 2, "local +x", ["casing"], B),
     "flame_holder": e("flame_holder", "Keeps the flame in place in fast air.", "Its rim is stacked between the spray bars and the liner. Without it the air would blow the flame out of the back.", "The V shape leaves calm, swirling air behind it where the flame can stay. Two rings and six arms pass the flame across the whole duct.", J("Fingers welded to the casing", "They could not be taken out for replacement, and this is one of the hottest parts."), "Nickel alloy for strength in hot gas.", dict(rings=2, arms=6, sheet_mm=1.5, rim_length_mm=X_S3 - X_S2), ["temperature"], 3, "local +x", ["spray_bars"], B),
     "liner": e("liner", "Keeps the flame off the outer wall.", "Centred by a slotted collar at each end and held endwise by the nozzle. Without it the casing would carry pressure and full flame heat at once.", "Air flows through the gap behind it and out through the holes. The waves stiffen the thin sheet, and the holes with the gap behind them damp noise.", J("A smooth sheet", "A thin smooth tube buckles more easily and has no give when it heats up faster than the casing."), "This nickel alloy forms and welds well as thin sheet and resists oxidation.", dict(wall_mm=T_LINER, holes=NW * NH, hole_mm=D_HOLE, waves=NW, length_mm=X_S4 - X_S3), ["temperature"], 4, "local +x", ["flame_holder"], B),
     "nozzle": e("nozzle", "Turns hot pressurised gas into thrust.", "Screwed to the rear of the casing; it also closes in the liner. Without it the gas would leave slowly.", "It narrows, then widens, and its outlet changes from round to a curved slot that follows the circle of rocket chambers. The slanted end makes the side towards the chambers longer.", J("A round, square-cut outlet", "It leaves gaps between the round outlets and the chamber circle and does not follow the engine's shape."), "Weldable nickel alloy; its surface colours show where it runs hottest.", dict(wall_mm=2.8, inlet_bore_mm=2 * NOZ_H[0], throat_height_mm=2 * min(NOZ_H), outlet_width_mm=2 * NOZ_W[-1], outlet_height_mm=2 * NOZ_H[-1], screws=N_NOZB), ["temperature", "pressure", "load"], 5, "local +x", ["casing"], B),
     "fuel_ring": e("fuel_ring", "Feeds all six spray bars from one pipe.", "Its six feet sit on flat pads on the casing. Without it each bar would need its own supply pipe.", "The pipe gets thinner away from the inlet because less fuel is left in it. It is open on the engine side, where the fuel gas ring passes close by.", J("A closed ring", "There is less room on the engine side, and an open ring can also grow freely when its temperature changes."), "Stainless steel keeps its toughness with cold hydrogen and is easy to weld.", dict(inlet_bore_mm=12.0, wall_mm=1.8, feet=len(A_BAR)), ["pressure"], 6, "local -x", ["casing"], B),
     "silver_blanket": e("silver_blanket_[12]", "Shields the parts beside the burner entry from heat.", "Two halves close around the widening front of the casing and are laced together. Without them the nearby fuel gas ring and the duct would heat each other.", "Two equal halves can be put on after the pipes. It is thinner on the side facing the fuel gas ring, where space is short.", J("One closed sleeve", "It could not pass over the joint and the fuel ring."), "A shiny silver face reflects heat.", dict(thickness_min_mm=1.8, thickness_max_mm=1.8 + 4.2, halves=2), ["temperature"], 7, "local +z", ["casing"], B),
     "igniter": e("igniter", "Lights the burner.", "Bolted to a pad on the casing with its tip in a hole of the liner. Without it the fuel would not start to burn.", "It sits just behind the flame holder, where the air is calm.", J("An igniter in front of the flame holder", "The air is too fast there for a small flame to survive."), "Stainless steel body; the cooler outer end carries the cable.", dict(count_per_burner=1, clearance_mm=0.5), ["temperature"], 8, "local, straight out from its pad", ["casing"], B),
     "flame_sensor": e("flame_sensor", "Tells the control system that the burner is alight.", "Bolted to its own pad and looks through a hole in the liner. Without it unburned fuel could pass unnoticed.", "It looks at the calm zone behind the flame holder. Fins on its body shed heat before it reaches the cable.", J("Only a temperature sensor", "Metal warms slowly, so it would report a lost flame late."), "Bronze carries heat away from the sensing end well.", dict(count_per_burner=1, clearance_mm=0.5), ["temperature"], 9, "local, straight out from its pad", ["casing"], B),
     "support": e("support", "Passes the push of the burner into the engine frame.", "A saddle under the casing with a foot bolted to the thrust ring. Without it the long duct would carry the burner's weight and thrust.", "Three webs run from the foot to the saddle, with space between them for the two bolts.", J("A closed ring clamp", "It could not pass over the fuel pads and the rear flange, so it was split into a saddle and a strap."), "Titanium is strong for its weight and carries heat poorly, which protects the thrust ring.", dict(bore_mm=2 * RC, width_mm=26.0, bolts=2), ["load", "temperature"], 10, "local -y", ["casing"], B),
     "support_strap": e("support_strap", "Closes the support around the burner.", "Fits over the casing, with two screws into the saddle. Without it the burner could lift out of the saddle.", "A thin band with raised edges is stiff but light, and a small gap at the ends leaves room for tightening.", J("Welding the saddle to the casing", "The burner could then not be taken off the bracket."), "Same titanium as the saddle, so both grow equally.", dict(bore_mm=2 * RC, screws=2), ["load"], 11, "local +y", ["support"], B),
     "neck": e("neck", "Carries the spare air past the pumps and outward around the rocket chambers.", "Joins the flexible section to the burner. Without it the spare air has no way to the burner.", "A long gentle S-bend loses less pressure than two elbows. Two guide plates are made in one piece with it, and ring ribs stiffen the thin wall.", J("Guide plates made as a loose insert", "A curved insert cannot be slid into a curved pipe, so they became part of the duct."), "This nickel alloy welds well and copes with hot intake air.", dict(wall_mm=RO - RI, bore_mm=2 * RI, ribs=len(RIBS), guide_plates=2, guide_plate_mm=T_VANE, sideways_shift_mm=L.R_BYP1 - L.R_BYP0), ["pressure", "temperature"], 12, "local -x", ["casing"], D),
     "joint_clamp": e("joint_clamp_[12]", "Holds the duct and the burner together.", "Its V-shaped groove squeezes two tapered rims against each other. Without it the joint would open.", "Two equal halves with two screws take far less time to open than a ring of bolts and need less room.", J("A bolted flange", "It would be wider and heavier, and the nearby fuel ring leaves little space for a tool."), "Stainless steel is tough and slides well on the rims.", dict(halves=2, screws=2, width_mm=19.0), ["load", "pressure"], 13, "local +z", ["neck", "casing"], D),
     "gold_blanket": e("gold_blanket_[12]", "Keeps the heat of the air inside the duct.", "Two halves close around the straight part and are laced together. Without them the pumps beside the duct would be warmed.", "Only the straight part next to the pumps is wrapped. The bend stays bare so that its welds and sensors can be inspected.", J("Wrapping the whole duct", "It would hide the welds and sensors and add weight where nothing nearby needs protection."), "Gold reflects heat very well and does not tarnish.", dict(thickness_min_mm=1.8, thickness_max_mm=1.8 + 4.6, halves=2), ["temperature"], 14, "local +z", ["neck"], D),
     "harness": e("harness", "Brings the temperature readings of the duct to one plug.", "Clipped to four ribs, with a branch to each of four sensors. Without it the control system could not see how hot the duct is.", "It rests on the ribs, so it stays clear of the hot wall.", J("Four separate cables", "Each would need its own clips and plug."), "Glass-fibre sleeving does not melt near hot metal.", dict(clips=4, sensors=4), ["temperature"], 15, "local, straight out from its clips", ["neck"], D),
     "bellows": e("bellows", "Lets the duct change length and move a little.", "Welded between the front flange and the curved duct. Without it heat growth would push on the air cooler.", "Several shallow folds share the movement. They are kept low so that the flange bolts can be drawn out past them.", J("Higher folds", "The first version had them, and they blocked the way of the flange bolts."), "This nickel alloy bends many times without cracking.", dict(wall_mm=0.8, folds=NBEL, fold_height_mm=HBEL, bore_mm=2 * RI), ["pressure", "temperature"], 16, "local -x", ["neck"], D),
     "flange": e("flange", "Joins the duct to the air cooler.", "Bolted to the cooler. Its inner sleeve runs through the flexible section, and three pins slide in lugs on the duct. Without it the duct has no front joint.", "The sleeve keeps fast air away from the folds. The pins hold the duct in line but let it slide. The rim is cut away between bolts to save weight.", J("No sleeve", "Air rushing over open folds makes them vibrate."), "This nickel alloy keeps its bolt grip when warm.", dict(bore_mm=2 * RI, thickness_mm=10.0, bolts=L.N_BYP, pins=3, pin_clearance_mm=0.7), ["pressure", "load"], 17, "local -x", ["bellows"], D),
     "seal": e("seal", "Stops air leaking from the front joint.", "Lies in a groove of the front flange and is pressed against the cooler. Without it air would leak between the two flat faces.", "Its open C shape is springy, so it keeps touching when the joint moves slightly.", J("A rubber ring", "Rubber hardens and fails in hot intake air."), "Springy nickel alloy keeps its shape when hot.", dict(height_mm=3.0, count_per_duct=1), ["pressure", "temperature"], 18, "local -x", ["flange"], D),
     "front_bolt": e("bolt_\\d\\d", "Clamps the front flange to the air cooler.", "Passes through the flange into the cooler's port. Without the bolts the joint opens under pressure.", "Twelve small bolts press the seal more evenly than a few large ones.", J("Wide flanged heads", "They would hit the flexible section when the bolts are drawn out."), "This steel keeps its grip when warm.", dict(count_per_duct=L.N_BYP, diameter_mm=L.D_BYP_BOLT, circle_mm=2 * L.BYP_BC), ["load"], 19, "local +x", ["flange"], E),
     "support_bolt": e("support_bolt_[12]", "Fastens the burner support to the thrust ring.", "Passes through the foot of the bracket into the ring. Without them the burner's push has no way into the frame.", "Placed on both sides of the middle web so that a tool can reach them from the rear.", J("One larger bolt", "The bracket could then turn around it."), "This steel is strong and keeps its grip when warm.", dict(count_per_duct=2, diameter_mm=8), ["load"], 20, "local +x", ["support"], E)}
if __name__ == "__main__":
    import json, os; from common import ROOT; os.makedirs(f"{ROOT}/src/why", exist_ok=True); json.dump(why(), open(f"{ROOT}/src/why/bypass.json", "w"), indent=1)
