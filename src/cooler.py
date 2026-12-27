"""Air cooler: a drum of thousands of hair-thin spiral tubes, its helium manifolds, support cage, bulkheads and hatched casing."""
import numpy as np
from manifold3d import Manifold, Mesh
from cad import *
import cad as CAD
from common import Part
import layout as L

G = "Air cooler"
N718, N625, TI, SS, A286, ZR = "Nickel alloy (Inconel 718)", "Nickel alloy (Inconel 625)", "Titanium 6Al-4V", "Stainless steel 321", "Steel A286 (fasteners)", "Zirconia thermal coating"
# ---------------------------------------------------------------- drum layout
NMOD, NSTAGE = 24, 4
XD0, LM = 1722.0, 165.0                       # first stage front, module length
XD1 = XD0 + NSTAGE * LM                       # 2382
RHI, RHO = 258.0, 424.0                       # inner and outer header centre radii
RH, RHB, RCOL = 8.6, 6.4, 10.0                # header outside, bore, end-collar radii
BAND = 22.0                                   # clear width owned by one module, measured square to its tubes (constant along an involute)
A0 = BAND * NMOD / (2 * np.pi)                # involute base circle: gives constant gaps from inside to outside
NCOL, UC = 6, 3.3                             # spiral columns per module, spacing
OD, ID, PX = 2.0, 1.4, 3.6                    # tube outside, bore, step along the axis inside a pack
NPACK, NROW, PPACK = 7, 4, 19.0               # rows stand in packs with a wider dark gap between, so the eye can read them from far away
X0R = (LM - (NPACK - 1) * PPACK - (NROW - 1) * PX) / 2      # what is left at both ends opens the view on to the spirals between two stages
PHI_I, PHI_O = np.sqrt(RHI ** 2 - A0 ** 2) / A0, np.sqrt(RHO ** 2 - A0 ** 2) / A0
COMBS = [.13, .38, .62, .87]
def rows(j): return X0R + (np.arange(NPACK)[:, None] * PPACK + np.arange(NROW) * PX).ravel()
TUBES_MODULE = sum(len(rows(j)) for j in range(NCOL)); TUBES = TUBES_MODULE * NMOD * NSTAGE
def e1(p): return np.array([np.cos(p), np.sin(p)])
def en(p): return np.array([np.sin(p), -np.cos(p)])                     # square to the tubes, outwards
def inv(p, u=0.0): return A0 * e1(p) + (A0 * p + u) * en(p)             # involute, offset u
C_I, C_O = inv(PHI_I), inv(PHI_O)
TH_I, TH_O = np.degrees(np.arctan2(C_I[1], C_I[0])), np.degrees(np.arctan2(C_O[1], C_O[0]))
def heat_drum(P):
    """Oxide colour of the polished tubes: a breath of blue where each tube leaves the hot feed tube, then gold, then bright metal as it dives inwards."""
    r = np.hypot(P[:, 1], P[:, 2]); d = np.hypot(P[:, 1] - C_O[0], P[:, 2] - C_O[1]); arc = np.clip(np.interp(r, ARC_R, ARC_S), 0, None)      # way along the tube from the hot end, mm
    T = np.interp(arc, [0, 10, 24, 48, 90, 150, 300], [705, 695, 625, 590, 555, 505, 300])
    return np.where(d < RCOL + .3, 545, T)
P_ = np.linspace(PHI_O, PHI_I, 60); ARC_R, ARC_S = (A0 * np.sqrt(1 + P_ ** 2))[::-1], (A0 * (PHI_O ** 2 - P_ ** 2) / 2)[::-1]
def column(j, k):
    """Centre line (y,z) of column j with k steps in the spiral, both ends turned into the headers."""
    s = j - (NCOL - 1) / 2; u = s * UC; b = np.radians(22.0) * s; g = .5 * b; out = []
    ds = 21.0
    def end(C, ph, sg):
        d, n = sg * e1(ph), en(ph); q = C + RH * (np.cos(b) * d + np.sin(b) * n); t = np.cos(g) * d + np.sin(g) * n
        p0 = q - 1.1 * t; ph1 = ph + sg * ds / (A0 * ph); p1 = inv(ph1, u); t1 = sg * e1(ph1); h = np.linalg.norm(p1 - q) * .38; m = max(3, k // 8)
        z = np.linspace(0, 1, m + 1)[:, None]; B = (1 - z) ** 3 * q + 3 * (1 - z) ** 2 * z * (q + h * t) + 3 * (1 - z) * z ** 2 * (p1 - h * t1) + z ** 3 * p1
        return np.vstack([p0, B]), q - 3.6 * t, ph1
    A, a0, pa = end(C_I, PHI_I, 1); Z, z0, pz = end(C_O, PHI_O, -1); mid = [inv(p, u) for p in np.sqrt(np.linspace(pa ** 2, pz ** 2, k + 1))[1:-1]]
    return np.vstack([A, mid, Z[::-1]]), np.vstack([a0, A[1:], mid, Z[1:][::-1], z0])
def tubes(r, n, k, bore=False):
    """All tubes of a module as one mesh of separate closed tubes (they never touch each other)."""
    V, F, o = [], [], 0; a = (np.arange(n) + .5) * 2 * np.pi / n; ca, sa = np.cos(a), np.sin(a)
    for j in range(NCOL):
        P = column(j, k)[1 if bore else 0]; d = np.diff(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; T = np.vstack([d[0], d[1:] + d[:-1], d[-1]]); T /= np.linalg.norm(T, axis=1)[:, None]; N = np.stack([T[:, 1], -T[:, 0]], 1); m = len(P)
        yz = P[:, None] + r * ca[None, :, None] * N[:, None]; x = np.broadcast_to(r * sa, (m, n)); R = np.concatenate([x[..., None], yz], 2).reshape(-1, 3)
        i = np.arange((m - 1) * n).reshape(m - 1, n); q = np.roll(i, -1, 1); f = np.concatenate([np.stack([i, q, q + n], 2).reshape(-1, 3), np.stack([i, q + n, i + n], 2).reshape(-1, 3)])
        c = np.arange(1, n - 1); e = (m - 1) * n; f = np.concatenate([f, np.stack([0 * c, c + 1, c], 1), np.stack([e + 0 * c, e + c, e + c + 1], 1)])
        for xr in rows(j): V.append(R + [xr, 0, 0]); F.append(f + o); o += len(R)
    V, F = np.concatenate(V), np.concatenate(F); s = Manifold(Mesh(V.astype(np.float32), F.astype(np.uint32)))
    if s.volume() < 0: s = Manifold(Mesh(V.astype(np.float32), F[:, ::-1].astype(np.uint32)))
    return s
def at_yz(m, c): return m.translate((0, float(c[0]), float(c[1])))
def comb(q, w=.8, light=False):
    p = PHI_I + (PHI_O - PHI_I) * q; c, d, n = inv(p), e1(p), en(p); h = BAND / 2 - .45; M = np.eye(4); M[1:3, 0] = 0; M[:3, 0] = (1, 0, 0); M[:3, 1] = (0, *n); M[:3, 2] = np.cross(M[:3, 0], M[:3, 1]); M[1:3, 3] = c
    m = box((X0R - 3, -h, -w / 2), (LM - X0R + 3, h, w / 2))
    return put(m, M)
def header_profile(b):
    p = [(0, b), (LM, b), (LM, RCOL), (LM - 4, RCOL), (LM - 11, RH), (11, RH), (4, RCOL), (0, RCOL)]; q = []
    for k in range(NPACK - 1, 0, -1): xm = X0R + k * PPACK - (PPACK - (NROW - 1) * PX) / 2; q += [(xm + 1.1, RH), (xm + .7, RH + .8), (xm - .7, RH + .8), (xm - 1.1, RH)]      # braze collars in the gaps between packs
    return p[:5] + q + p[5:]
def header_solid(c, n): return at_yz(rev(header_profile(0), n), c)
def module_full():
    out = U(header_solid(C_I, 24), header_solid(C_O, 24), tubes(OD / 2, 8, 50), [comb(q) for q in COMBS])
    return cut(out, tubes(ID / 2, 6, 50, True), [at_yz(cyl(RHB, -1, LM + 1, 24), c) for c in (C_I, C_O)])
def module_light():
    H = lambda c: at_yz(rev(header_profile(RHB), 24), c)
    return U(H(C_I), H(C_O), tubes(OD / 2, 4, 21), [comb(q) for q in COMBS])

# ---------------------------------------------------------------- numbers shared by the rest of the module
XR0, XR1 = XD1, XD1 + 8.0                     # rear tube plate 2382..2390
XLIP = 2404.0                                 # where the bypass mouths start
XBF, XWEB = 2474.0, 2481.0                    # rear bulkhead front face, web
N = 144
def bolt(d, l, head='flange', washer=True): return U(CAD.bolt(d, l, head, washer), cyl(.4 * d, -1, .4 * d, 12))      # filled under the washer
HB = (1742.0, 2066.0); HL = 302.0; HW = 55.0 / 2; RHO_C = 34.0     # hatch openings: starts, length, half angle, corner radius
RL0, RL1, RS1, RP1 = 540.0, 546.0, 547.2, 556.0                    # hatch lip, shield, panel radii
XJ1, XJ2 = 1757.0, 2353.0                     # casing joints: front ring | cage | rear ring
XT = 2055.0                                   # trunnions and lugs
R_CR, X_CR, HR_CR = 292.0, 2436.0, 18.0       # cold ring
R_HR, X_HR, HR_HR = 388.0, 2438.0, 18.5       # hot ring
WALL = 2.5
T_IN, T_IN_HUB = 12.0, 10.0                                   # intake flange thickness assumed for the bolts
def face(P, w0, w1): return P
def strip(u, w, p0, p1, x0, x1, n=26, w1=None):
    """Curved bar that follows the tube spiral at offset u."""
    p = np.linspace(p0, p1, n); ww = np.linspace(w, w1 or w, n) / 2; return prism(np.array([inv(a, u + h) for a, h in zip(p, ww)] + [inv(a, u - h) for a, h in zip(p[::-1], ww[::-1])]), x0, x1)
def hdr_holes(r, x0, x1, n=24): m = U(at_yz(cyl(r, x0, x1, n), C_I), at_yz(cyl(r, x0, x1, n), C_O)); return ring(m, NMOD)
T_ROD = [TH_O + 15 * (2 * k + .5) for k in range(12)]; R_ROD, RR = 441.0, 2.6
def rod_holes(x0, x1): return [put(cyl(RR, x0, x1, 12), rx(t) @ shift(0, R_ROD)) for t in T_ROD]
# ---------------------------------------------------------------- drum plates
def mid_plate():
    """Slim: an eye round every feed tube, two thin hoops and spiral arms, so it does not hide the spirals behind it."""
    t = 1.6; eyes = U(at_yz(cyl(12.4, -t, t, 24), C_I), at_yz(cyl(12.4, -t, t, 24), C_O))
    m = U(tube(445, 435.4, -t, t, N), tube(250.5, 245.5, -t, t, 96), ring(U(eyes, strip(0, 3, PHI_I + .025, PHI_O - .02, -t, t)), NMOD))
    return cut(m, hdr_holes(RCOL, -9, 9), rod_holes(-9, 9))
def front_plate():
    m = U(tube(447, 408, 1714, XD0, N), tube(276, 240, 1714, XD0, 96), ring(strip(0, 7, PHI_I + .06, PHI_O - .04, 1716, XD0), NMOD))
    return cut(m, rod_holes(1716, XD0 + 1), [put(cyl(5, 1700, 1730, 16), rx(TH_O + 15 * k + 7.5 + (3.4 if k % 2 else 0)) @ shift(0, 418)) for k in range(24)])
def rear_plate():
    m = U(tube(447, 238, XR0, XR1, N), tube(447, 444, XR1 - .01, XLIP, N)); pk = [strip(u, 6.4, PHI_I + .28, PHI_O - .2, XR0 + 3.5, XR1 + 1) for u in (-4.6, 4.6)]
    return cut(m, hdr_holes(RHB, XR0 - 1, XR1 + 1), ring(U(pk), NMOD), rod_holes(XR0 - 1, XR0 + 6))
# ---------------------------------------------------------------- front bulkhead
def dome(t):
    a = np.linspace(0, 90, 13) * D2R; return [(1709 + t + 62 * np.sin(q), 228 * np.cos(q) + t * .3) for q in a[:-1]] + [(1709 + t + 62, 0)]
def front_bulkhead():
    o = dome(5); i = dome(0)
    m = rev([(1700, 383), (1700, 425), (1714, 446), (1714, 234)] + o[:-1] + [(o[-1][0], 0), (i[-1][0], 0)] + i[:-1][::-1] + [(1709, 234), (1709, 383)], N)
    fl = [(1702, 60), (1709.5, 60), (1709.5, 384), (1702, 384)]
    env = rev([(1702, 0), (1702, 386), (1711, 386), (1711, 234)] + [(p[0] + 2, p[1]) for p in dome(0)[:-1]] + [(1773, 0)], N)
    ribs = both(U(ring(box((1702, 30, -2), (1800, 386, 2)), 18), tube(190, 184, 1702, 1790, 72), tube(312, 307, 1702, 1715, 96), tube(70, 64, 1702, 1790, 48)), env)
    hub = both(cyl(34, 1702, 1790, 36), env)
    m = U(m, ribs, hub)
    return cut(m, [put(cyl(L.DA_IN / 2 + .3, 1690, 1720, 12), rx(360 * (k + .5) / L.NA_IN) @ shift(0, L.RA_IN_BC)) for k in range(L.NA_IN)], [put(cyl(8.6, 1705, 1720, 24), rx(360 * (k + .5) / L.NA_IN) @ shift(0, L.RA_IN_BC)) for k in range(L.NA_IN)], cyl(16, 1690, 1764, 24))
# ---------------------------------------------------------------- helium manifolds
def ell(xc, rc, t, hx, hr, n, p=2.6):
    a = np.arange(n) * 2 * np.pi / n; c, s = np.cos(a), np.sin(a); k = (np.abs(c) ** p + np.abs(s) ** p) ** (-1 / p); r = rc + hr * k * s; return np.stack([xc + hx * k * c, r * np.cos(t * D2R), r * np.sin(t * D2R)], 1)
def ringpipe(xc, rc, hx, hr, w, n=20, k=60): T = np.arange(k) * 360 / k; return skin([ell(xc, rc, t, hx(t) - w, hr - w, n) for t in T], True)
def taper(big, small, tp): return lambda t: small + (big - small) * (.5 + .5 * np.cos((t - tp) * D2R)) ** .8
def branch(r0, r1, xr, a, r_out, r_end, dr, over=0.0):
    P = smooth([(XR1 + 2, r0, 0), (XR1 + 8, r0, 0), pol(XR1 + 24, r0 + (r1 - r0) * .35, a * .35), pol(xr - 6, r1, a)], 6); P = np.vstack([(XR1 - over, r0, 0), P]); s = np.linspace(0, 1, len(P)); return sweep(P, r_out + (r_end - r_out) * s - dr, 0, 12)
LEAN = 7.0
def hot_manifold():
    hx = taper(33, 17, 90); f = lambda w, o: [ringpipe(X_HR, R_HR, hx, HR_HR, w), ring(branch(RHO, R_HR, X_HR, LEAN, 9, 12.5, 2.8 if w else 0, o), NMOD, TH_O)]
    A = [(XBF, 470, 0), (X_HR, 470, 0), (X_HR, R_HR + 6, 0)]; P = fillet(A, 37, 7); s = np.linspace(0, 1, len(P)) ** 1.5; pipe = lambda w: rotx(sweep(P if not w else np.vstack([[XBF + 2, 470, 0], P]), (38 - 8 * s if not w else np.r_[38, 38 - 8 * s]) - w * 1.0 - (.0 if not w else .5), 0, 36), 90)
    m = cut(U(f(0, 0), pipe(0), rotx(move(weld(38, 2470), 0, 470, 0), 90)), f(WALL, 2), pipe(2.5)); return m
def loft_port(w, x0, x1):
    R = []
    for x in np.linspace(x0, x1, 12):
        s = np.clip((XBF - x) / (XBF - X_CR - 4), 0, 1); e = s * s * (3 - 2 * s); a = np.arange(36) * 2 * np.pi / 36; R.append(np.stack([np.full(36, x), 330 + (R_CR + 5 - 330) * e + (35 + (20 - 35) * e - w) * np.cos(a), (35 + 9 * e - w) * np.sin(a)], 1))
    return rotx(skin(R), 210)
def cold_manifold():
    hx = taper(33, 17, 210); f = lambda w, o: [ringpipe(X_CR, R_CR, hx, HR_CR, w), ring(branch(RHI, R_CR, X_CR, LEAN, 8.6, 12, 2.4 if w else 0, o), NMOD, TH_I)]
    return cut(U(f(0, 0), loft_port(0, XBF, X_CR)), f(WALL, 2), loft_port(3, XBF + 1, X_CR))
def heat_cold(P): return np.full(len(P), 300.0)
def heat_hot(P): r = np.hypot(P[:, 1], P[:, 2]); return 1080 - 420 * np.clip((P[:, 0] - 2440) / 34, 0, 1) * (r > 425)
# ---------------------------------------------------------------- core inlet duct, bypass mouths
def core_duct():
    s = np.linspace(0, 1, 13); x = XR1 + 6 + (XBF - 6 - XR1 - 6) * s; r = 240 - 40 * (s * s * (3 - 2 * s))
    return cut(rev([(XR1, 240)] + list(zip(x, r)) + [(XBF, 200), (XBF, 218), (XBF - 5, 218), (XBF - 7, 206)] + list(zip(x[1:-1][::-1], r[1:-1][::-1] + 4)) + [(XR1 + 5, 246), (XR1, 246)], N), ring(put(cyl(2.2, XBF - 9, XBF + 1, 12), shift(0, 212)), 24, 7.5)) 
XN0 = 2364.0
def mouth_rings(w):
    X = np.r_[XLIP - (XLIP - XN0) * np.cos(np.linspace(0, 90, 8) * D2R)[:-1], np.linspace(XLIP, XBF, 13)]; a = np.arange(96) * 2 * np.pi / 96; c, s = np.cos(a), np.sin(a); out = []
    for x in X:
        h = 29.75 - 5.75 * np.sqrt(max(0, 1 - ((XLIP - x) / (XLIP - XN0)) ** 2)) if x < XLIP else 24.0
        e = np.clip((x - XLIP) / (XBF - XLIP), 0, 1); e = e * e * (3 - 2 * e); p = 9 - 7 * e; k = (np.abs(c) ** p + np.abs(s) ** p) ** (-1 / p); r = 492 + (45 + w) * k * c; t = np.minimum(h + w / 478 / D2R, 30.0) * k * s
        y, z = r * np.cos(t * D2R), r * np.sin(t * D2R); out.append(np.stack([np.full(96, x), (1 - e) * y + e * (L.R_BYP0 + (65 + w) * c), (1 - e) * z + e * (65 + w) * s], 1))
    return out
def mouth():
    m = skin(mouth_rings(3.0), inner=mouth_rings(0.0)); return biggest(cut(m, tube(449, 400, 2300, XLIP, N), tube(600, 536.8, 2300, XLIP, N)))
def mouth_env(): return skin(mouth_rings(3.4)[7:])
# ---------------------------------------------------------------- casing
def wedge(h, g=0.0, r=900.0):
    """Sector +-h degrees, sides moved in by g mm."""
    P = [(g / np.sin(h * D2R), 0), (r, (r - g / np.sin(h * D2R)) * np.tan(h * D2R)), (r, -(r - g / np.sin(h * D2R)) * np.tan(h * D2R))]; return prism(P, -10, HL + 10)
def hatch_shape(r0, r1, g):
    """Rounded hatch outline (x 0..HL, centred on t=0) between two radii, inset by g."""
    m = both(tube(r1, r0, g, HL - g, N), wedge(HW, g)); q = RHO_C - g; C = []
    for sx in (0, 1):
        for sz in (-1, 1):
            xc = RHO_C if not sx else HL - RHO_C; tc = sz * (HW - RHO_C / 545 / D2R); b = cut(box((-1 if not sx else 0, 500, -1 if sz < 0 else 0), (1 if sx else 0, 600, 1 if sz > 0 else 0)).scale((q + 4, 1, q + 4)), put(cyl(q, 480, 620, 48), aim((0, 0, 0), (0, 1, 0)))); C.append(put(b, shift(xc) @ rx(tc)))
    return cut(m, C)
def fast_pos():
    g = 7.5; a = HW - g / 548 / D2R; ac = HW - RHO_C / 548 / D2R; P = [(x, s * a) for s in (-1, 1) for x in np.linspace(RHO_C + 4, HL - RHO_C - 4, 6)] + [(x, t) for x in (g, HL - g) for t in np.linspace(-ac, ac, 12)]; return P
def hatch():
    q = lambda x, t: min(x, HL - x) < 27 or abs(t) > HW - 27 / 548 / D2R or (abs(x - HL / 2) < 26 and abs(abs(t) - 14) < 3.2)
    pk = isogrid(RP1, 14, HL - 14, 0, 6.2, 2.6, 72, skip=q); base = hatch_shape(RS1, 551.5, .9); pad = hatch_shape(551, RP1, 14.5); m = cut(U(base, pad), pk); add, sub = [], []
    for x, t in fast_pos():
        M = shift(x) @ rx(t) @ aim((0, 0, 0), (0, 1, 0)); add.append(put(U(cyl(5.6, 550.5, 553, 12), rev([(541.9, 0), (558, 0), (558, 3.2), (556.8, 4.3), (553, 4.3), (553, 1.9), (541.9, 1.9)], 12)), M)); sub.append(put(prism(ngon(2.3, 6), 555.4, 560), M))
    for x in np.arange(7) * (HL - 28) / 7 + 14 + 39.4 * .0:
        pass
    hnd = [rotx(sweep(fillet([(HL / 2 - 20, 549, 0), (HL / 2 - 20, 572, 0), (HL / 2 + 20, 572, 0), (HL / 2 + 20, 549, 0)], 9, 15), 2.6, 0, 10), t) for t in (-14, 14)]
    return cut(U(m, add, hnd), sub)
def shield():
    M = [put(cyl(4.2, 530, 560, 8), shift(x) @ rx(t) @ aim((0, 0, 0), (0, 1, 0))) for x, t in fast_pos()]; return cut(U(hatch_shape(RL1, RS1, .9), hatch_shape(RL0, RL1 + .01, 16.5)), M)
T_HATCH = [30 + 60 * k for k in range(6)]
def T_EDGE(): return [t for t in np.arange(0, 360, 7.5)]
def casing(mouths):
    """The whole casing in one piece; build() saws it at the two joint planes."""
    pr = [(1700, 540), (2465, 540), (XBF, 545), (XBF, 575), (2463, 575), (2463, 552), (2436, 552), (2410, 548), (2388, 548), (2382, 556), (HB[1] + HL, 556), (HB[0] - 12, 556), (HB[0] - 16, 547), (1712, 547), (1712, 575), (1700, 575)]
    m = rev(pr, N); op = []
    for x in HB:
        for t in T_HATCH: op += [put(hatch_shape(RL1, 640, 0), shift(x) @ rx(t)), put(hatch_shape(500, RL1 + .01, 15.5), shift(x) @ rx(t))]
    rec = [put(cyl(4.2, 541.5, 560, 8), shift(x + a) @ rx(t + b) @ aim((0, 0, 0), (0, 1, 0))) for a, b in fast_pos() for x in HB for t in T_HATCH]
    m = cut(m, op, rec)
    add = [ring(put(cbox((1711, 545, -2), (1729, 562, 2), .6), eye()), 24, 7.5), ring(hull(np.array([(x, r, z) for z in (-1.8, 1.8) for x, r in ((2386, 545), (2464, 545), (2464, 570), (2392, 555))])), 36, 5)]
    # crossing pads for trunnions, lugs and drains; longeron ribs; sensor bosses
    add += [put(rev([(530, 0), (566, 0), (566, 34), (564.5, 35.5), (548, 38), (530, 38)], 48), shift(XT) @ rx(60 * k) @ aim((0, 0, 0), (0, 1, 0))) for k in range(6)]
    add += [put(cbox((x0, 550, s * 17 - 3), (x1, 562, s * 17 + 3), 1), rx(60 * k)) for k in range(6) for s in (-1, 1) for x0, x1 in ((1762, 2014), (2096, 2348))]
    bs = [(x, 60 * k) for k in range(6) for x in (1800, 1890, 2160, 2280)]; plug = lambda x, t: put(cut(U(rev([(545, 0), (563, 0), (563, 9), (549, 11.5), (545, 11.5)], 24), prism(ngon(6.4, 6), 562.5, 569)), cyl(2, 566, 570, 8)), shift(x) @ rx(t) @ aim((0, 0, 0), (0, 1, 0))); add += [plug(x, t) for x, t in bs]
    for xj in (XJ1, XJ2): add += [put(U(cbox((xj - 13, 550, -14), (xj - .0, 566, 14), 1), cbox((xj, 550, -14), (xj + 13, 566, 14), 1), [put(rod(3.2, xj - 21, xj + 21, .6, 12), shift(0, 561, z)) for z in (-8, 8)], [put(prism(ngon(5.4, 6), a, b), shift(0, 561, z)) for z in (-8, 8) for a, b in ((xj - 18, xj - 12.9), (xj + 12.9, xj + 18))]), rx(60 * k)) for k in range(6)]
    m = U(m, add); inner = cyl(540, 1690, 2465, N)
    cutters = [inner, [put(cyl(5.3, 1690, 1720, 12), rx(360 * (k + .5) / L.NA) @ shift(0, L.RA_BC)) for k in range(L.NA)], ring(mouth_env(), 6), [put(cyl(5, 520, 560, 12), shift(XT) @ rx(t) @ aim((0, 0, 0), (0, 1, 0))) for t in (240, 300)], [put(cyl(3, 520, 580, 12), shift(2424) @ rx(t) @ aim((0, 0, 0), (0, 1, 0))) for t in T_PURGE], put(cyl(6, 520, 600, 16), shift(X_FR) @ rx(45) @ aim((0, 0, 0), (0, 1, 0))), [put(cyl(4, 556, 566.1, 12), shift(XT) @ rx(60 * k) @ aim((0, 0, 0), (0, 1, 0)) @ rx(45 + 90 * j) @ shift(0, 25)) for k in range(6) for j in range(4)]]
    return cut(m, cutters)
T_PURGE = [10 + 30 * k for k in range(12)]
T_RIM = [360 * (k + .5) / 48 for k in range(48)]; T_RIM = [t for t in T_RIM if min(abs((t - s + 180) % 360 - 180) for s in L.T_STRUT) > 4.2]
R_RIM = 566.5
def rear_ring(c):
    b = put(bolt(6, 24, "cap"), aim((0, 0, 0), (-1, 0, 0))); return U(c, [put(b, shift(2463) @ rx(t) @ shift(0, R_RIM)) for t in T_RIM])
# ---------------------------------------------------------------- rear bulkhead
def rear_bulkhead():
    add = [tube(575, 200, XBF, XWEB, N), tube(575, 556, XBF, L.XB, N), tube(246, 200, XBF, L.XB, N), tube(405, 398, XBF, 2496, N)]; sub = [cyl(200, 2460, 2510, N)]
    def boss(r, t, ro, top=L.XB): add.append(put(rev([(XBF, 0), (top, 0), (top, ro - 1), (top - 1, ro), (XWEB + 4, ro), (XWEB, ro + 4), (XBF, ro + 4)], None), rx(t) @ shift(0, r)))
    def hole(M, d, dep=24.0): sub.append(put(cyl(d / 2 + .3, -dep, 1, 12), M))
    for i, t in enumerate(L.T_BYP):
        boss(L.R_BYP0, t, L.BYP_FL); F = L.port_frame(f"BYP_{i}"); sub.append(put(cyl(65, -40, 2, 96), rx(t) @ shift(L.XB, L.R_BYP0))); [hole(F @ rx(360 * (k + .5) / L.N_BYP) @ shift(0, L.BYP_BC), L.D_BYP_BOLT) for k in range(L.N_BYP)]
    for nm, r, t in (("HE_HOT_OUT", 470, 90), ("HE_COLD_IN", 330, 210)):
        q = L.P[nm]; F = L.port_frame(nm); boss(r, t, q["fl"][0]); sub.append(put(cyl(q["ri"], -40, 2, 36), F)); [hole(F @ rx(360 * (k + .5) / q["fl"][2]) @ shift(0, q["fl"][1]), q["fl"][3]) for k in range(q["fl"][2])]
    for t in L.PODS.values():
        for r, a in L.POD_PADS: boss(r, t + a, 17); hole(rx(t + a) @ shift(L.XB, r), 10)
    for t in L.T_STRUT: boss(540, t, 34); [hole(rx(t) @ shift(L.XB, 540) @ rx(45 + 90 * j) @ shift(0, 22), 8) for j in range(4)]
    for k in range(L.N_CORE_IN): hole(L.port_frame("CORE_AIR_IN") @ rx(360 * (k + .5) / L.N_CORE_IN) @ shift(0, L.BC_CORE_IN), L.D_CORE_IN)
    add += ring(cbox((XBF + 1, 240, -2.5), (2495, 560, 2.5), .8), 36, 5); add += ring(cbox((XBF + 1, 320, -1.6), (2489, 560, 1.6), .5), 36, 0)
    sub += [put(cyl(3.0, XBF - 1, XBF + 15, 12), rx(t) @ shift(0, R_RIM)) for t in T_RIM]
    m = both(U(add), cyl(575, XBF, L.XB, N)); return cut(m, sub)
# ---------------------------------------------------------------- lines and fittings
X_FR, R_FR = 1721.0, 494.0
def frost_ring(fr):
    noz = put(rev([(3.5, 0), (13, 0), (13, 1.3), (9, 2.6), (3.5, 3.2)], 10), aim((X_FR, R_FR, 0), (.9, -.35, 0))); post = lambda t: rotx(skin([np.stack([X_FR + q[:, 0], np.full(len(q), r), q[:, 1]], 1) for r in (R_FR + 2, 545) for q in [airfoil(15, .3, 0, 9) - [7.5, 0]]]), t)
    m = U(torus(R_FR, 5, X_FR, 0, 12, 96), ring(noz, 48), [post(30 + 60 * k) for k in range(6)], put(cyl(6.5, R_FR + 2, 545, 16), shift(X_FR) @ rx(45) @ aim((0, 0, 0), (0, 1, 0))))
    m = cut(m, torus(R_FR, 3.3, X_FR, 0, 10, 96), ring(put(cyl(.8, 0, 20, 8), aim((X_FR, R_FR, 0), (.9, -.35, 0))), 48), put(cyl(4, R_FR, 560, 16), shift(X_FR) @ rx(45) @ aim((0, 0, 0), (0, 1, 0)))); return both(m, cyl(540, 1690, 1760, N))
def frost_feed():
    A = shift(X_FR) @ rx(45) @ aim((0, 0, 0), (0, 1, 0)); return cut(put(U(cyl(6, 540.0, 562, 16), rev([(558, 0), (572, 0), (572, 7), (560, 9), (558, 9)], 24), prism(ngon(9, 6), 562, 568), rev([(571, 0), (584, 0), (584, 5.5), (582, 7), (571, 7)], 20)), A), put(cyl(4, 530, 600, 16), A), tube(557.0, 540, 1700, 1735, N))
def purge_half():
    a = np.linspace(0, 180, 61); P = [pol(2424, 566, t) for t in a]; P = np.vstack([P[0], P[0] + .4 * et(0), P[1:-1], P[-1] - .4 * et(180), P[-1]]); leg = lambda t: put(rev([(540, 0), (565, 0), (565, 5), (556, 5), (553, 9), (540, 9)], 16), shift(2424) @ rx(t) @ aim((0, 0, 0), (0, 1, 0))); hole = lambda t: put(cyl(2.4, 530, 566, 12), shift(2424) @ rx(t) @ aim((0, 0, 0), (0, 1, 0)))
    T = [t for t in T_PURGE if t < 180]; return cut(U(sweep(P, 4.5, 0, 12), [leg(t) for t in T], [put(cyl(7, -4, 4, 16), aim(pol(2424, 566, t), et(t))) for t in (5, 175)]), sweep(P[1:-1], 3, 0, 10), [hole(t) for t in T])
def pad_bolts(): return [put(bolt(7.4, 9, "hex"), shift(6) @ rx(45 + 90 * j) @ shift(0, 25)) for j in range(4)]
def pad_base(): return rev([(0, 0), (6, 0), (6, 32), (5, 33), (0, 33)], 48)
def trunnion():
    g = [hull(np.array([(5, 14, -2.5), (5, 31, -2.5), (30, 14, -2.5), (5, 14, 2.5), (5, 31, 2.5), (30, 14, 2.5)])) for _ in (0,)]; m = U(pad_base(), rev([(5, 0), (74, 0), (74, 15), (72, 17), (46, 17), (45, 16.4), (44, 17), (40, 17), (38, 21), (34, 21), (30, 17.5), (14, 19), (5, 25)], 36), [ring(q, 4) for q in g], pad_bolts()); return cut(m, rev([(-1, 0), (60, 0), (64, 9), (76, 9), (76, 0)][:1] + [(80, 0), (80, 9.5), (12, 9.5), (6, 6), (-1, 6)], 24))
def lug():
    body = hull([put(cyl(17, -6, 6, 36), shift(48) @ aim((0, 0, 0), (0, 0, 1))), cbox((4, -27, -6), (8, 27, 6), 1)]); m = U(pad_base(), body, put(cyl(20, -8, 8, 36), shift(48) @ aim((0, 0, 0), (0, 0, 1))), [hull(np.array([(5, y, 0) for y in (-9, 9)] + [(5, y, s * 22) for y in (-3, 3)] + [(34, y, 0) for y in (-3, 3)])) for s in (-1, 1)], pad_bolts()); return cut(m, put(cyl(11, -20, 20, 36), shift(48) @ aim((0, 0, 0), (0, 0, 1))))
def drain(t):
    P = np.vstack([(XT, 576, 0), fillet([(XT, 578, 0), (XT, 591, 0), (XT + 150, 591, 0), (XT + 400, 591, 0), (XT + 424, 602, 0)], 26, 9)]); Y = aim((0, 0, 0), (0, 1, 0))
    clip = [U(cbox((x - 5, 545, -9), (x + 5, 586, 9), 1), put(rod(8, x - 5, x + 5, .8, 16), shift(0, 591)), put(bolt(5, 3, "hex"), shift(x, 563.5, 14) @ Y), cbox((x - 5, 545, 0), (x + 5, 563.5, 20), .8)) for x in (XT + 60, XT + 175, XT + 278)]
    m = U(put(pad_base(), shift(XT, 566) @ Y), put(rev([(5, 0), (18, 0), (18, 7.5), (13, 12), (5, 12)], 24), shift(XT, 566) @ Y), sweep(P, 5, 0, 12), [put(b, shift(XT, 566) @ Y) for b in pad_bolts()], clip, sweep(P[-2:], 7, 0, 12))
    return cut(m, sweep(np.vstack([(XT, 560, 0), P[1:], P[-1:] + (P[-1:] - P[-2:-1]) * .2]), 3.4, 0, 10))

def build():
    P = []
    def add(id, name, fn, mat, pr, M=None, ex=(0, 0, 0), touches=(), cover=False, notes="", **k):
        if isinstance(pr, Manifold): pr = Proto(pr, **k)
        P.append(Part(id, name, G, fn, mat, pr, M, tuple(float(q) for q in ex), list(touches), cover, notes)); return pr
    nt = f"{TUBES_MODULE} open tubes in this module, {TUBES} in the drum; tube outside {OD} mm, bore {ID} mm."
    m = Proto(module_full(), module_light(), heat_drum, "polished")
    for s in range(NSTAGE):
        for k in range(NMOD):
            fr = "cool_front_plate" if s == 0 else f"cool_mid_plate_{s}"; bk = "cool_rear_plate" if s == 3 else f"cool_mid_plate_{s+1}"
            add(f"cool_module_{s+1}_{k+1:02d}", f"Spiral tube module, stage {s+1}, number {k+1}", f"Cools the hot intake air that flows between its {TUBES_MODULE} thin tubes by carrying cold helium inside them; the drum has {TUBES:,} such tubes.", N625, m, shift(XD0 + s * LM) @ rx(15 * k), np.array([(s - 1.5) * 90 - 60, 0, 0]) + 130 * er(15 * k + TH_O), [fr, bk], notes=nt)
    add("cool_front_plate", "Front drum plate", "Closes the front ends of all the helium feed tubes and holds the first ring of tube modules.", N625, front_plate(), None, (-330, 0, 0), ["cool_front_bulkhead"], finish="machined")
    mp = Proto(mid_plate(), finish="machined")
    for s in (1, 2, 3): add(f"cool_mid_plate_{s}", f"Spiral support plate {s}", "Holds the tube modules in line where two stages meet, with arms that follow the spiral so air can pass.", N625, mp, shift(XD0 + s * LM), ((s - 2) * 90 - 60, 0, 0), [f"cool_module_{s}_01", f"cool_module_{s+1}_01"])
    add("cool_rear_plate", "Rear drum plate", "Passes helium between the ring pipes and the tube modules, and stops air slipping past the tubes.", N625, rear_plate(), None, (190, 0, 0), ["cool_cold_manifold", "cool_hot_manifold", "cool_core_duct"], finish="machined")
    rd = Proto(rod(RR, 1716, XR0 + 6, .5, 12), finish="polished")
    for k, t in enumerate(T_ROD): add(f"cool_rod_{k+1:02d}", f"Drum tie rod {k+1}", "Ties the five drum plates together so the stack of tube modules cannot shift.", N625, rd, rx(t) @ shift(0, R_ROD), 200 * er(t) + [-60, 0, 0], ["cool_front_plate", "cool_rear_plate", "cool_mid_plate_1", "cool_mid_plate_2", "cool_mid_plate_3"])
    add("cool_front_bulkhead", "Front bulkhead", "Closes the front of the drum so all the air has to go through the tubes.", N625, front_bulkhead(), None, (-420, 0, 0), ["cool_front_plate"], finish="machined")
    b8 = Proto(put(bolt(L.DA_IN, 5 + T_IN_HUB - 1, "cap", False), aim((1705, 0, 0), (1, 0, 0))))
    for k in range(L.NA_IN): add(f"cool_hub_bolt_{k+1:02d}", f"Front bulkhead bolt {k+1}", "Clamps the front bulkhead to the intake's centre body.", A286, b8, rx(360 * (k + .5) / L.NA_IN) @ shift(0, L.RA_IN_BC), (-370, 0, 0), ["cool_front_bulkhead"])
    hot = add("cool_hot_manifold", "Hot helium ring pipe", "Gathers the heated helium from all the outer feed tubes and sends it to the heater.", N625, hot_manifold(), None, (270, 0, 0), ["cool_rear_plate", "cool_rear_bulkhead"], heat=heat_hot)
    add("cool_cold_manifold", "Cold helium ring pipe", "Shares the cold helium out evenly to all the inner feed tubes.", SS, cold_manifold(), None, (270, 0, 0), ["cool_rear_plate", "cool_rear_bulkhead"], finish="polished")
    add("cool_core_duct", "Compressor air duct", "Guides the cooled air smoothly from the middle of the drum into the compressor.", TI, core_duct(), None, (300, 0, 0), ["cool_rear_plate", "cool_rear_bulkhead"], finish="machined")
    mo = Proto(mouth(), heat=lambda q: 620 + 0 * q[:, 0], finish="brushed")
    for k in range(6): add(f"cool_bypass_mouth_{k+1}", f"Spare-air mouth {k+1}", "Gathers the spare air around the drum smoothly into one of the six side ducts.", N625, mo, rx(60 * k), 150 * er(60 * k) + [330, 0, 0], ["cool_rear_bulkhead", "cool_rear_plate"])
    rb = rear_bulkhead(); add("cool_rear_bulkhead", "Rear bulkhead", "Closes the back of the casing and carries the ducts, pumps, compressor and thrust struts behind it.", N625, rb, None, (450, 0, 0), ["cool_case_rear"], finish="machined")
    c = casing(None); a, r = c.split_by_plane((1, 0, 0), XJ2); b, f = r.split_by_plane((1, 0, 0), XJ1)
    add("cool_case_front", "Front casing ring", "Joins the casing to the intake and frames the front row of hatches.", N625, f, None, (-160, 0, 0), ["cool_case_cage"], finish="machined")
    add("cool_case_cage", "Casing cage", "Carries the loads from front to rear past the hatch openings.", N625, b, None, (0, 0, 0), ["cool_case_front", "cool_case_rear"], finish="machined")
    add("cool_case_rear", "Rear casing ring", "Wraps the spare-air mouths and bolts the casing to the rear bulkhead.", N625, rear_ring(a), None, (160, 0, 0), ["cool_rear_bulkhead"], finish="machined")
    b10 = Proto(put(bolt(L.DA, 12 + T_IN + 1), aim((1712, 0, 0), (1, 0, 0))))
    for k in range(L.NA): add(f"cool_case_bolt_{k+1:02d}", f"Casing bolt {k+1}", "Clamps the cooler casing to the intake.", A286, b10, rx(360 * (k + .5) / L.NA) @ shift(0, L.RA_BC), (-230, 0, 0), ["cool_case_front"])
    h, sh = Proto(hatch(), finish="machined"), Proto(shield(), finish="coated")
    for i, x in enumerate(HB):
        for k, t in enumerate(T_HATCH):
            M = shift(x) @ rx(t); nn = f"{i+1}_{k+1}"; own = ["cool_case_cage", "cool_case_front" if i == 0 else "cool_case_rear"]
            add(f"cool_hatch_{nn}", f"Access hatch {i*6+k+1}", "Comes off so the tube drum can be inspected and cleaned.", TI, h, M, np.array([(i - .5) * 60, 0, 0]) + 420 * er(t), [f"cool_shield_{nn}"], True)
            add(f"cool_shield_{nn}", f"Hatch heat shield {i*6+k+1}", "Seals the rim of its hatch and keeps the hot air off the metal panel.", ZR, sh, M, np.array([(i - .5) * 60, 0, 0]) + 340 * er(t), own, True)
    tr = Proto(trunnion(), finish="machined"); lg = Proto(lug(), finish="machined"); pd = lambda t: shift(XT) @ rx(t) @ aim((0, 566, 0), (0, 1, 0), (0, 0, 1))
    for k, t in enumerate((0, 180)): add(f"cool_trunnion_{k+1}", f"Mounting pin {k+1}", "Carries the engine's weight in its stand and lets it turn over for work.", A286, tr, pd(t), 200 * er(t), ["cool_case_cage"])
    for k, t in enumerate((60, 120)): add(f"cool_lug_{k+1}", f"Lifting eye {k+1}", "Gives a crane a strong point to lift the engine by.", A286, lg, pd(t), 200 * er(t), ["cool_case_cage"])
    dr = Proto(cut(drain(0), both(rotx(c, -240), box((XT + 39, 500, -40), (2500, 640, 40)))), finish="polished")
    for k, t in enumerate((240, 300)): add(f"cool_drain_{k+1}", f"Water drain {k+1}", "Lets water that settles in the casing run out at its lowest side.", SS, dr, rx(t), 200 * er(t), ["cool_case_cage"])
    add("cool_frost_ring", "Frost-control spray ring", "Sprays a fine mist into the air ahead of the drum so ice does not block the tubes.", N625, frost_ring(None), None, (-250, 0, 0), ["cool_case_front"], finish="polished")
    add("cool_frost_feed", "Spray ring inlet", "Feeds the frost-control spray ring from outside the casing.", SS, frost_feed(), None, np.array([-160, 0, 0]) + 120 * er(45), ["cool_case_front"])
    pg = Proto(biggest(cut(purge_half(), both(c, box((2400, -700, -5), (2460, 700, 700))))), finish="polished")
    for k in range(2): add(f"cool_purge_{k+1}", f"Helium flushing pipe {k+1}", "Flushes the closed space behind the spare-air mouths with dry helium.", SS, pg, rx(180 * k), np.array([160, 0, 0]) + 130 * er(90 + 180 * k), ["cool_case_rear"])
    return P

# ---------------------------------------------------------------- why each part is the way it is
def why():
    W = {}
    def w(k, match, purpose, fits, reason, mat, dims, cond, order, frm, seats, rejected, bench="", **x):
        W[k] = dict(match=match, purpose=purpose, how_it_fits=fits, why_this_design=reason, rejected=[dict(option=a, why_not=b) for a, b in rejected], material_why=mat, dimensions=dims, conditions_wanted=cond, assembly=dict(order=order, arrives_from=frm, seats_on=seats, bench=bench, **x))
    F, A = [-1, 0, 0], [1, 0, 0]; drum, case, nose = "tube drum on the rear bulkhead", "casing", "front bulkhead with its bolts"
    turn = round(np.degrees(PHI_O - PHI_I - np.arctan(PHI_O) + np.arctan(PHI_I)))
    so = {f"cool_module_{s}_{k:02d}": 7 + 2 * (4 - s) for s in (1, 2, 3, 4) for k in range(1, NMOD + 1)}
    w("spiral_module", r"^cool_module_\d_\d\d$", f"Takes the heat out of the air. Hot air passes between {TUBES_MODULE} thin tubes while cold helium runs inside them, and the drum holds {TUBES:,} tubes in all.",
      "Its two feed tubes end flat against the drum plates or the next module, so helium runs straight through the stack. If a joint opened, helium would leak into the air and the module would come loose.",
      f"The tubes follow a curve that keeps the gap to the next tube the same from the inside to the outside, so air meets the same resistance everywhere. Each tube winds {turn} degrees round the drum, which gives it a long path and lets it bend when it grows with heat.",
      "This nickel alloy keeps its strength when hot, does not rust in hot damp air and can be drawn into very thin tube.", dict(tube_outside_mm=OD, bore_mm=ID, tube_wall_mm=round((OD - ID) / 2, 2), feed_tube_bore_mm=2 * RHB, tube_step_along_mm=PX, count_tubes=TUBES_MODULE, clearance_to_next_module_mm=1.6), ["pressure", "temperature"], 7, F, ["rear_plate", "mid_plate"],
      [("Straight tubes from inside to outside", "They would be far too short to cool the air, and could not flex when one end is hot and the other cold."), ("Finned plates", "They weigh more for the same cold surface and frost closes the narrow slots first."), ("One single spiral drum", "One leaking tube would spoil the whole drum; separate modules can be changed.")], drum, order_of=so)
    w("mid_plate", r"^cool_mid_plate_\d$", "Keeps two stages of tube modules in line and stops the feed tubes from shaking.", "The collars of two modules meet inside each of its holes and the tie rods pass through its rim. Without it the long stack of feed tubes would bend and rattle.",
      "Its thin arms lie along the spiral, edge-on to the inward air, so they block almost none of it.", "The same nickel alloy as the tubes: it keeps its shape in the hottest incoming air.", dict(thickness_mm=3.2, collar_hole_mm=2 * RCOL, arms=NMOD), ["temperature", "load"], 8, F, ["spiral_module"],
      [("A full disc", "Heavy, and it would make one tube row next to it work badly."), ("Straight spokes", "They would cross the tubes at an angle and hide more of them from the air.")], drum, order_of={f"cool_mid_plate_{s}": 8 + 2 * (3 - s) for s in (1, 2, 3)})
    w("rear_plate", r"^cool_rear_plate$", "Connects the ring pipes to the tube modules and keeps air from slipping past the drum at the back.", "Ring pipe branches end on its back, feed tubes on its front, and its rim meets the spare-air mouths. If it leaked, hot air would reach the compressor uncooled.",
      "One plate makes all the helium joints flat, so they can be sealed the same way. Pockets between spiral ribs take out weight.", "The same nickel alloy as the tubes and the other plates, so they all grow alike when heated.", dict(thickness_mm=XR1 - XR0, feed_hole_bore_mm=2 * RHB, count_feed_holes=2 * NMOD), ["pressure", "temperature"], 6, F, ["cold_ring", "hot_ring", "core_duct", "bypass_mouth"],
      [("Joining each feed tube to its own pipe", "Forty-eight separate pipe ends would have to line up at once, with no flat face to seal on.")], drum)
    w("tie_rod", r"^cool_rod_\d\d$", "Squeezes the drum plates together and keeps them from turning against each other.", "Each rod passes through the three spiral plates and ends in the front and rear plates. Without the rods the feed tubes alone would carry the drum's weight.",
      "Twelve thin rods outside the tubes carry the load with little blockage of the incoming air.", "A nickel alloy instead of bolt steel, because the rods stand in the hottest incoming air.", dict(rod_diameter_mm=2 * RR, count=12), ["load", "temperature"], 14, F, ["rear_plate"], [("A solid outer sleeve with slots", "It would hide the tubes from the air and grow at a different rate.")], drum)
    w("front_plate", r"^cool_front_plate$", "Closes the front ends of the feed tubes and holds the first stage in place.", "The feed tubes end flat against it and the front bulkhead backs it up. If it lifted, helium would escape from the front of every module.", "A closed plate needs no separate plugs: one flat face does the work of forty-eight caps.", "A nickel alloy that stands the hottest air, which flows past its outer edge.", dict(thickness_mm=XD0 - 1714), ["pressure", "temperature"], 15, F, ["spiral_module", "tie_rod"],
      [("A plug in every feed tube", "Forty-eight more small seals that could each leak.")], drum)
    w("hub_bolt", r"^cool_hub_bolt_\d\d$", "Holds the front bulkhead tightly to the centre of the intake.", "Its head sits in a round pocket in the bulkhead, just under the front drum plate, and its thread goes into the intake. If it came loose, hot air would leak into the drum's middle.", "The heads are sunk so the drum plate can lie flat on the bulkhead, and it also keeps them from backing out.", "Fastener steel that keeps its grip when hot.", dict(diameter_mm=L.DA_IN, count=L.NA_IN), ["load", "temperature"], 16, A, ["front_bulkhead"], [("Bolts put in from the intake side", "The intake's centre body leaves no room to turn them.")], nose)
    w("front_bulkhead", r"^cool_front_bulkhead$", "Shuts the front of the drum, so the only way in for the air is through the tubes.", "It is bolted to the centre of the intake and the front drum plate rests on it. Without it the air would take the short way and reach the compressor hot.", "The middle bulges backwards: a dome is stiffer than a flat plate and it turns the air towards the compressor. Ribs on the front stiffen it.", "A heat-proof nickel alloy, because uncooled air flows along its rim.", dict(wall_mm=5.0, ribs=18, count_holes=L.NA_IN), ["pressure", "temperature"], 17, F, ["front_plate"], [("A flat thick plate", "It would be heavier and leave a dead corner where the air must turn.")], nose)
    w("cold_ring", r"^cool_cold_manifold$", "Shares cold helium evenly between the twenty-four inner feed tubes.", "One end sits on the rear bulkhead opening, and its branches end on the rear drum plate. If a branch blocked, one slice of the drum would stop cooling.", "The ring gets smaller away from its inlet because less helium is left to carry, and the branches lean the way the flow turns.", "Stainless steel stays tough when cold and is easy to weld into curved shapes.", dict(wall_mm=WALL, branches=NMOD, inlet_bore_mm=2 * L.P["HE_COLD_IN"]["ri"]), ["pressure", "temperature", "flow"], 3, F, ["rear_bulkhead"], [("A ring of constant size", "The far side would get slow, uneven flow for more weight.")], drum)
    w("hot_ring", r"^cool_hot_manifold$", "Collects the hot helium from the twenty-four outer feed tubes and leads it to the heater.", "Its branches start at the rear drum plate and its single outlet ends at the bulkhead. If it broke, the engine would lose the gas that drives its turbine.", "It grows towards its outlet as every branch adds helium. It lies just inside the spare-air mouths, with its outlet between two of them.", "A nickel alloy that can be welded and stays sound at the highest helium temperature.", dict(wall_mm=WALL, branches=NMOD, outlet_bore_mm=2 * L.P["HE_HOT_OUT"]["ri"]), ["pressure", "temperature", "flow"], 4, F, ["rear_bulkhead"], [("Placing the ring outside the casing", "Twenty-four hot pipes would have to pass through the casing wall.")], drum)
    w("core_duct", r"^cool_core_duct$", "Leads the cooled air from the middle of the drum into the compressor without a sharp edge.", "It sits between the rear drum plate and the rear bulkhead, inside the cold ring. Without it the air would tumble around the ring pipes and the compressor would get uneven flow.", "The opening narrows in one smooth curve, which speeds the air up gently and evenly.", "Titanium is light, and only air that is already cold touches this part.", dict(wall_mm=4.0, outlet_bore_mm=2 * L.R_CORE_IN), ["pressure", "temperature"], 5, F, ["rear_bulkhead"], [("Letting the compressor reach forward to the drum", "The compressor would become longer and the ring pipes would have no room.")], drum)
    w("bypass_mouth", r"^cool_bypass_mouth_\d$", "Leads the air that the drum does not need into one of six side ducts.", "It rests on the rear bulkhead round a duct opening and meets the next mouth at a thin leading edge. Without it the air would hit a flat wall between the openings and lose pressure.", "Its shape changes smoothly from a slice of a ring to a circle. The hollow edge between two mouths leaves room for the hot helium outlet.", "Nickel alloy sheet, because this air has not been cooled at all.", dict(wall_mm=3.0, outlet_bore_mm=130.0, count=6), ["pressure", "temperature"], 2, F, ["rear_bulkhead"], [("Six plain holes in the bulkhead", "Air would pile up on the flat metal between the holes.")], drum)
    w("rear_bulkhead", r"^cool_rear_bulkhead$", "Forms the back wall of the casing. The compressor, the pumps, the side ducts and the thrust struts are all fixed to it.", "The rear casing ring bolts to its rim and the whole drum stands on its front face. If it bent, the shafts behind it would lose their alignment.", "A thin web with ribs and raised round pads puts metal only where something is bolted on.", "A heat-proof nickel alloy, because hot spare air runs through its six large openings.", dict(web_thickness_mm=XWEB - XBF, depth_mm=L.XB - XBF, large_openings=9), ["load", "pressure", "temperature"], 1, A, [], [("A solid thick disc", "Several times heavier for little more stiffness."), ("Titanium", "Lighter, and used in the first version, but it goes soft where the hot spare air passes through.")], drum)
    w("case_rear", r"^cool_case_rear$", "Closes the casing around the spare-air mouths and fixes it to the rear bulkhead.", "It slides over the mouths and is bolted to the bulkhead rim; the cage is bolted to its front. If it leaked, high-pressure hot air would blow on the pumps behind.", "A closed ring with ribs, because this end carries the push of the engine and needs no hatches.", "The same nickel alloy as the cage, so the joint does not work loose when heated.", dict(wall_mm=7.0, bore_mm=2 * RL0), ["pressure", "load", "temperature"], 18, A, [], [("One casing in one piece", "It could not be machined inside, and one crack would scrap all of it.")], case)
    w("purge_pipe", r"^cool_purge_\d$", "Keeps air and damp out of the closed space behind the spare-air mouths by filling it with dry helium.", "Each half lies round the rear casing ring, with short legs over holes in the wall. Without it, damp could freeze on the cold ring and helium leaks could not be noticed there.", "Two half rings can be put on from the sides after the casing is built; a closed ring would not pass the flanges.", "Stainless steel tube is easy to bend and does not rust.", dict(bore_mm=6.0, tube_outside_mm=9.0, count=2), ["pressure"], 19, "outward", ["case_rear"], [("One closed ring", "It would have to go on before the casing flanges, and could never be changed.")], case, arrives_of={"cool_purge_1": [0, 0, 1], "cool_purge_2": [0, 0, -1]})
    w("case_cage", r"^cool_case_cage$", "Carries the push and the weight of the engine past the twelve hatch openings.", "It is bolted between the front and rear casing rings; the hatches rest on its ledges. If a bar failed, the casing would twist and the hatches would leak.", "Six straight bars and one ring leave the largest openings possible while still giving a stiff frame.", "A nickel alloy that stands the hot air on its inner side; stronger alloys lose their strength at that heat.", dict(bore_mm=2 * RL0, ledge_thickness_mm=RL1 - RL0, bars=6, openings=12), ["load", "pressure", "temperature"], 20, F, ["case_rear"], [("A closed cylinder", "Nobody could inspect or clean the tubes without taking the engine apart.")], case)
    w("case_front", r"^cool_case_front$", "Joins the cooler casing to the intake and frames the front of the first hatches.", "The intake is bolted to its front rim and the cage to its back. If the joint opened, hot air would escape before it is cooled.", "Ribs between the bolts spread the load of the rim into the thin wall behind it.", "The same nickel alloy as the rest of the casing, for equal growth when hot.", dict(bore_mm=2 * L.RA_OUT, wall_mm=7.0, count_bolt_holes=L.NA), ["pressure", "load", "temperature"], 21, F, ["case_cage"], [("Welding the casing to the intake", "The drum could then never be taken out to the front.")], case)
    w("frost_ring", r"^cool_frost_ring$", "Sprays a fine mist into the air ahead of the drum, so that frost does not close the gaps between the tubes.", "Six flat posts hold it in the front casing ring; a seventh brings the liquid in. Without it, damp air could freeze on the coldest tubes and block them.", "A thin ring with many small nozzles wets the air evenly and blocks little of the passage.", "A nickel alloy that stands both the hot air around it and the cold wet spray inside it.", dict(tube_outside_mm=10.0, bore_mm=6.6, nozzles=48), ["pressure", "flow"], 22, F, ["case_front"], [("A few large nozzles", "They would leave dry stripes where frost could start.")], case)
    w("frost_feed", r"^cool_frost_feed$", "Brings the frost-control liquid through the casing wall to the spray ring.", "It fits in a hole in the front casing ring, right above the hollow post of the spray ring. If it were missing, the ring would stay dry.", "A separate fitting can be put in from outside after the ring is in place.", "Stainless steel, like the ring it feeds.", dict(bore_mm=8.0), ["pressure"], 23, list(er(45)), ["case_front"], [("One piece with the ring", "The ring could not then be slid into the casing.")], case)
    side = {f"cool_trunnion_{k+1}": list(er(t)) for k, t in enumerate((0, 180))} | {f"cool_lug_{k+1}": list(er(t)) for k, t in enumerate((60, 120))} | {f"cool_drain_{k+1}": list(er(t)) for k, t in enumerate((240, 300))}
    pk = lambda p: {i: [round(float(q), 6) for q in v] for i, v in side.items() if i.startswith(p)}
    w("trunnion", r"^cool_trunnion_\d$", "Lets the engine hang in its stand and turn over, so people can work on every side.", "It is bolted to a flat round pad where a bar and the middle ring of the cage cross. Anywhere else the thin casing would dent.", "A tapered hollow pin with four ribs is stiff at its foot and light at its end.", "Strong steel, because a small pin carries a large weight.", dict(foot_diameter_mm=66.0, pin_diameter_mm=34.0, count=2), ["load"], 24, "outward", ["case_cage"], [("Straps round the casing", "They would cover the hatches.")], case, arrives_of=pk("cool_trunnion"))
    w("lift_eye", r"^cool_lug_\d$", "Gives a crane hook a safe place to hold the engine.", "It is bolted to the same kind of pad as the mounting pins, one on each side of the top. Without it a sling would press on pipes and hatches.", "The eye is thicker round its hole, where the hook presses.", "Strong steel that bends before it breaks.", dict(eye_bore_mm=22.0, count=2), ["load"], 25, "outward", ["case_cage"], [("One eye at the very top", "The top of the casing is a hatch, and one hook would let the engine swing.")], case, arrives_of=pk("cool_lug"))
    w("drain", r"^cool_drain_\d$", "Lets water run out of the lowest part of the casing.", "Its foot covers a hole in a pad on the cage and two clips rest on the casing bar. Without it, water could collect, freeze and block the lower tubes.", "The pipe runs along the bar, out of the way of the hatches, and is held in two places so it cannot shake.", "Stainless steel, because it is often wet.", dict(bore_mm=6.8, tube_outside_mm=10.0, count=2), ["pressure"], 26, "outward", ["case_cage"], [("An open hole", "Hot air would blow out of it all the time.")], case, arrives_of=pk("cool_drain"))
    rad = lambda p: {f"cool_{p}_{i+1}_{k+1}": [round(float(q), 6) for q in er(t)] for i in (0, 1) for k, t in enumerate(T_HATCH)}
    w("hatch_shield", r"^cool_shield_\d_\d$", "Keeps the hot air away from the metal hatch and seals its edge.", "It lies between the hatch and the ledge of the casing frame and fills the opening. Without it hot air would leak at the edge and overheat the hatch.", "Seal and heat shield are one piece, so there is no joint between them where hot air could creep in.", "This ceramic lets very little heat through and stands the hot air.", dict(edge_thickness_mm=round(RS1 - RL1, 2), middle_thickness_mm=round(RS1 - RL0, 2), count=12), ["temperature", "pressure"], 27, "outward", ["case_cage"], [("A bare metal hatch", "It would need a heavier alloy and be too hot to have cables near it.")], "", arrives_of=rad("shield"))
    w("hatch", r"^cool_hatch_\d_\d$", "Covers an opening through which the tubes can be inspected and cleaned.", "It presses the heat shield on to the frame with a row of fasteners that stay in the hatch. If it were loose, the hot air under pressure would push it out.", "Triangular pockets cut from the outside leave a thin skin with ribs in three directions, stiff against pressure for little weight.", "Titanium is light and strong, and the ceramic shield keeps it cool enough.", dict(count=12, skin_mm=2.6, fasteners=len(fast_pos())), ["pressure", "load", "temperature"], 28, "outward", ["hatch_shield"], [("A plain thick panel", "About twice as heavy for the same stiffness."), ("Hatches welded shut", "The tubes could never be cleaned.")], "", arrives_of=rad("hatch"))
    w("case_bolt", r"^cool_case_bolt_\d\d$", "Clamps the cooler casing to the intake.", "It goes through the front rim of the casing into the rim of the intake. If too few held, hot air would leak between the two rims.", "Many bolts close together press the joint evenly all the way round.", "Fastener steel that keeps its squeeze when hot.", dict(diameter_mm=L.DA, count=L.NA), ["load", "temperature"], 29, A, ["case_front"], [("A clamp ring", "It would hide the joint and need one very large bolt.")])
    return W
if __name__ == "__main__":
    import json; json.dump(why(), open("src/why/cooler.json", "w"), indent=1)
