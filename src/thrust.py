"""Thrust structure (ring, 12 struts, 6 links) and plug nozzle. See layout.py.
Plug contour: G. Angelino, "Approximate method for plug nozzle design", AIAA Journal 2(10), 1964: straight characteristics from the outer lip; the wall radius follows from
continuity through the cone each characteristic sweeps. Lip radius = outer lip of the twelve bells; the design Mach number is solved so that the curve passes the contract's two end points."""
import numpy as np
from functools import lru_cache
from cad import *
from common import Part
import layout as L

TI, NI, NI6, CU, ST, CF, BR = "Titanium 6Al-4V", "Nickel alloy (Inconel 718)", "Nickel alloy (Inconel 625)", "Copper alloy (GRCop-42)", "Steel A286 (fasteners)", "Carbon fibre composite", "Bearing steel 440C"
TS, PN = "Thrust structure", "Plug nozzle"
X0, X1 = L.X_PLUG0, L.X_PLUG1
NT = 192                                       # facets of the plug wall: 16 per jet, 2 per cooling channel
NCH = 96                                       # cooling channels
# ------------------------------------------------------------------ plug contour
def _angelino(Me, re, g=1.2, n=3000):
    M = np.linspace(1.001, Me, n); k = np.sqrt((g + 1) / (g - 1)); q = lambda m: np.sqrt(m * m - 1); nu = lambda m: k * np.arctan(q(m) / k) - np.arctan(q(m))
    eps = lambda m: 1 / m * (2 / (g + 1) * (1 + (g - 1) / 2 * m * m)) ** ((g + 1) / 2 / (g - 1)); a = np.arcsin(1 / M) + nu(Me) - nu(M)
    r = re * np.sqrt(np.clip(1 - eps(M) / eps(Me) * M * np.sin(a), 0, 1)); return (re - r) / np.tan(a), r
@lru_cache(None)
def _contour():
    re = L.RF - L.L_EXIT * np.sin(L.CANT * D2R) + L.CH_RE * np.cos(L.CANT * D2R); lo, hi = 3.0, 5.0
    f = lambda Me: (lambda x, r: np.interp(-L.R_PLUG1, -r, x) - np.interp(-L.R_PLUG0, -r, x))(*_angelino(Me, re))
    for _ in range(40): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) < X1 - X0 else (lo, m)
    x, r = _angelino(lo, re); return x - np.interp(-L.R_PLUG0, -r, x) + X0, r
R_SH = 284.5                                   # outside radius of the forward shell just behind the thrust ring
def r_ax(x):
    """Outside radius before fluting: straight cone, then the Angelino curve; the corner is rounded by averaging over a short length."""
    x = np.asarray(x, float); cx, cr = _contour()
    g = lambda q: np.where(q < X0, R_SH + (L.R_PLUG0 - R_SH) * (q - 3266) / (X0 - 3266), np.interp(q, cx, cr))
    w = np.clip((x - 3500) / 40, 0, 1) * np.clip((3640 - x) / 40, 0, 1) * 22; return np.mean([g(x + w * s) for s in np.linspace(-1, 1, 21)], 0)
sm = lambda s: (lambda q: q * q * (3 - 2 * q))(np.clip(s, 0, 1))
FL = 12.5                                      # deepest point of a scallop
def r_out(x, t):
    """Fluted outside: one shallow scallop where each round jet lands."""
    x = np.asarray(x, float); d = FL * sm((x - 3490) / 100) * (1 - sm((x - 3655) / 265)); u = np.abs((np.asarray(t, float) - 15 + 15) % 30 - 15) / 15; return r_ax(x) - d * (1 - np.minimum(u, 1) ** 1.7) ** 1.15
def slope(x): return np.arctan((r_ax(x + 1.) - r_ax(x - 1.)) / 2)
def off(x, d): return d / np.cos(slope(np.asarray(x, float)))                              # wall thickness -> radial offset
TT = np.arange(NT) * 360 / NT; _c, _s = np.cos(TT * D2R), np.sin(TT * D2R)
def wall_ring(x, d, flat=None): r = (r_out(x, TT) if flat is None else np.full(NT, float(flat))) - (off(x, d) if d else 0); return np.stack([np.full(NT, x), r * _c, r * _s], 1)
XS = np.r_[3560, 3575, 3592, 3610, 3630, 3650, 3672, 3696, 3722, 3750, 3780, 3812, 3846, 3882, 3922, 3965, 4010, 4060, 4110, 4134, 4146, 4150.]
D_CU, D_JK, HOT = 6.0, 3.5, 2.0                # copper liner thickness, jacket thickness, copper left above a channel
_LAND = [(15 + 30 * k) for k in range(12)]
def heat_plug(v):
    x, t = v[:, 0], np.degrees(np.arctan2(v[:, 2], v[:, 1])) % 360; r = np.hypot(v[:, 1], v[:, 2]); u = (t % 30 - 15) * D2R * r
    jet = np.exp(-(u / (24 + .10 * (x - 3560))) ** 2) * np.exp(-((x - 3625) / 62) ** 2); w = np.abs((t % 30) - 15) * D2R * r; lane = np.abs(w - np.clip((x - 3600) * .33, 0, 200)); v2 = np.exp(-(lane / 11) ** 2) * np.exp(-((x - 3690) / 80) ** 2)
    e = (((t + 15) % 30) - 15) * D2R * r; mid = np.exp(-(e / 15) ** 2) * np.exp(-((x - 3850) / 95) ** 2); stripe = 26 * np.cos(np.radians(t * NCH))
    return 455 + 520 * jet + 210 * v2 + 260 * mid + 70 * sm((x - 4050) / 100) + stripe * (x > 3600) - 180 * (r < r_out(x, t) - 1.0)

# ------------------------------------------------------------------ thrust ring
def ring_solid(light=False):
    n = 144; H = L.X_TR1; S0 = L.chamber_frame(0); F = L.chamber_frame(0)
    base = U(rev([(3240, 292), (H, 292), (H, 302), (H - 1.5, 304), (3240, 304)], n), rev([(3246, 298), (3251.5, 298), (3251.5, 434), (3246, 434)], n), rev([(3240, 427), (H, 429), (H, 439), (H - 1, 440), (3241, 440), (3240, 439)], n))
    add, sub = [], []
    prof = np.array([(3241, 300), (3278, 300), (3290, 306), (3299, 325), (3300, 345), (3298, 372), (3286, 402), (3268, 421), (3261, 426), (3259, 434), (3241, 434)])
    web = Manifold.extrude(CrossSection([prof if _area(prof) > 0 else prof[::-1]]), 6.0).translate((0, 0, -3.0))
    cap = Manifold.extrude(CrossSection([prof if _area(prof) > 0 else prof[::-1]]) - CrossSection([prof if _area(prof) > 0 else prof[::-1]]).offset(-3.5, m3.JoinType.Miter), 10.0).translate((0, 0, -5.0))   # tee flange along the web's edge
    holes = [put(cyl(r, -9, 9, 16), aim((x, y, 0), (0, 0, 1))) for x, y, r in ((3277, 330, 10.5), (3281, 356, 9), (3274, 382, 8), (3264, 403, 5.5))]
    web = cut(U(web, cap), holes)
    seat = both(put(rev([(-62, 0), (-26, 0), (-26, 79.2), (-26.8, 80), (-62, 80)], 48), S0), rev([(3240, 291.9), (3300, 291.9), (3300, 456), (3240, 456)], n))
    for k in range(12):
        add += [rotx(web, 30 * k), rotx(seat, 30 * k)]
        t = 30 * k; add += [rotx(box((3240, 312, s * 12 - 2), (3250, 432, s * 12 + 2)), t) for s in (-1, 1)]            # front ribs beside each web
        add.append(put(rev([(3240, 0), (3251.5, 0), (3251.5, 12), (3240, 12)], 36), rx(t) @ shift(0, 313)))                 # boss for the plug shell bolt
        sub.append(put(cyl(3.3, 3230, 3262, 12), rx(t) @ shift(0, 313)))
        sub += [put(cyl(rr, 3235, 3256, 16), rx(t + dt) @ shift(0, r)) for dt in (-3.7, 3.7) for r, rr in ((416, 6.0), (398, 4.0))]
    for t in L.T_STRUT:                                                                                                    # two-ear lug per strut
        for s in (-1, 1):
            z0, z1 = (8, 15) if s > 0 else (-15, -8); ear = lambda x, y, r, n=36: put(cyl(r, z0, z1, n), aim((x, y, 0), (0, 0, 1)))
            add.append(rotx(hull([ear(3240, 478, 16.5), box((3240, 446, z0), (3262, 450, z1))]), t))
            add.append(put(cyl(12, *((15, 16) if s > 0 else (-16, -15)), 36), rx(t) @ aim((3240, 478, 0), (0, 0, 1))))
        add.append(rotx(cbox((3240, 426, -15), (3262, 447, 15), 1), t))
    for t in L.T_BYP:
        add.append(rotx(cbox((3243, 420, -20), (3262, 440, 20), 1), t)); add += [rotx(hull(np.array([(3240, 424, z), (3258, 424, z), (3240, 452, z), (3246, 452, z), (3240, 424, z + 4), (3258, 424, z + 4), (3240, 452, z + 4), (3246, 452, z + 4)], float)), t) for z in (-20, 16)]
        sub += [put(cyl(4.1, 3247, 3263, 16), rx(t) @ shift(0, 432.5, z)) for z in (-14, 14)]
    for t in np.arange(12) * 30: add += [put(rev([(0, 0), (4, 0), (5, 3), (5, 5.5), (0, 6.5)], 12), rx(t + 7.5) @ aim((3251, 439, 0), (0, 1, 0)))]   # sensor bosses on the rim
    m = U(base, add)
    clear = put(U(cyl(66.15, -80, -20, 48), cyl(82, -26, 20, 48)), F); tap = [put(cyl(3.1, -46, -25, 12), F @ rx(30 * k + 15) @ shift(0, 73)) for k in range(0 if light else 12)]
    sub += [rotx(q, 30 * k) for k in range(12) for q in [clear] + tap]
    sub += [put(Zc(7, -17, 17, 24), rx(t) @ PM_B) for t in L.T_STRUT]
    return biggest(cut(m, sub, cyl(292, 3200, 3320, NT)))
def _area(p): return .5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))

# ------------------------------------------------------------------ struts.  Local frame: +X from the front pad to the thrust ring, y outwards, z along the pins
S_A, S_B = np.array([2500, 540., 0]), np.array([3240, 478., 0]); SL = float(np.linalg.norm(S_B - S_A)); SD = (S_B - S_A) / SL; SM = aim(S_A, SD, (0, 0, 1))
S_F = (2540 - 2500) / SD[0]                    # front pin
PM_A, PM_B = aim(S_A + SD * S_F, SD, (0, 0, 1)), aim(S_B, SD, (0, 0, 1))     # both pin joints, tilted with the strut
PAD_T0 = 45.0
GLUE = 0.06                                    # bond line between tube and fittings, also hides the different facet phase of the tube (see tube_frame)
def tube_frame(t):
    """Tube facets as in the contract's straight cad.sweep seen from the nearest pod, so that the pods' strut clamps fit exactly."""
    d = rx(t)[:3, :3] @ SD; pod = 30 + 60 * np.round((t - 30) / 60); N = np.cross(d, et(pod)); N /= np.linalg.norm(N); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = d, N, np.cross(d, N), rx(t)[:3, :3] @ S_A; return M
def Zc(r, z0, z1, n=36, x=0, y=0): return put(cyl(r, z0, z1, n), aim((x, y, 0), (0, 0, 1)))
def strut_protos():
    n = 36; pf = L.strut_point(0, 2540); T0, T1 = S_F + 74, SL - 62
    tube_ = tube(18, 15, T0, T1, n)
    def sleeve(a, nose): return [(a, nose - 1.5), (a + 1.5, nose), (a + 14, nose + .5), (a + 24, 20), (a + 30, 21.6), (a + 34, 22), (a + 36, 22), (a + 37, 21), (a + 62, 20), (a + 63, 20.8), (a + 67, 20.8), (a + 68, 19.4), (a + 72, 18.8), (a + 72, 18 + GLUE), (a + 26, 18 + GLUE), (a + 26, 15 - GLUE), (a + 56, 15 - GLUE), (a + 58, 13.5), (a + 58, 11), (a + 40, 9.5)]
    riv = lambda x: [put(rev([(0, 0), (1.9, 0), (1.5, 2), (0, 2.8)], 8), rx(60 * k) @ aim((x, 20.0, 0), (0, 1, 0))) for k in range(6)]
    a = T0 - 26; sf = U(rev(sleeve(a, 14) + [(a + 40, 8), (a, 8)], n), riv(a + 45), riv(a + 54))
    sf = cut(sf, [put(box((a - 1, 12.6, -20), (a + 11, 30, 20)), rx(180 * k)) for k in range(2)])                                   # spanner flats
    # rod end: plain eye, threaded shank, lock nut
    e = S_F; eye2 = lambda r: Zc(r, -8, 8, 36)
    re_ = cut(U(put(rev([(-6, 0), (6, 0), (6, 18.2), (4.8, 20), (-4.8, 20), (-6, 18.2)], 48), aim((0, 0, 0), (0, 0, 1))), eye2(12.5), hull([box((10, -15, -5.5), (12, 15, 5.5)), cyl(9.5, 27, 32, 24)]), rev([(27, 0), (27, 9.5), (33, 9.5), (34, 7.97), (a + 34 - e, 7.97), (a + 36 - e, 6), (a + 36 - e, 0)], 36),
        both(prism(ngon(14.8, 6), a - 10 - e, a - e), rev([(a - 10 - e, 0), (a - e, 0), (a - e, 13.6), (a - 1.2 - e, 14.8), (a - 8.8 - e, 14.8), (a - 10 - e, 13.4)], 24))), Zc(6, -9, 9, 24))
    # rear fitting: one-piece eye and sleeve, slimmer because it passes the fuel gas ring
    b = SL - T1 - 26; Rv = lambda pts: [(-x, min(r, 20.8)) for x, r in pts][::-1]
    rf = U(rev(Rv(sleeve(b, 17) + [(b + 40, 0), (b, 0)]), n), [q for x in (b + 45, b + 54) for q in riv(-x)], hull([Zc(17, -7, 7, 36), box((-25, -15, -7), (-24, 15, 7))]), hull([box((-25, -15, -7), (-24, 15, 7)), cyl(17, -b - 3, -b + 1, 36)]), eye2(11))
    rf = cut(rf, Zc(7, -9, 9, 24))
    # front pad with ears, pin and bolts (steel), in engine coordinates at t=0
    P = shift(*S_A); hub = cut(hull([put(prism(rrect(17, 17, 7, 3), 0, 9), rx(PAD_T0 + 90 * k) @ shift(0, 22 * .97)) for k in range(4)]), [put(cyl(9, -1, 12, 24), rx(PAD_T0 + 45 + 90 * k) @ shift(0, 37)) for k in range(4)])
    ears = [hull([put(Zc(14.5, s * 8 if s > 0 else -14, 14 if s > 0 else -8, 36), shift(*(pf - S_A))), box((8.5, -11 + 2, 8 if s > 0 else -14), (20, 8, 14 if s > 0 else -8))]) for s in (-1, 1)] + [hull([box((8, -9, s * 14 - 2), (9, 8, s * 14 + 2)), box((14, -6, s * 13 - 1), (14.5, 5, s * 13 + 1))]) for s in (-1, 1)]
    pad = U(hub, ears, [put(bolt(8, 22, "cap"), M) for M in [rx(PAD_T0 + 90 * k) @ shift(9, 22) for k in range(4)]]); pad = cut(put(pad, P), put(Zc(6, -20, 20, 24), PM_A))
    zp = aim((0, 0, 0), (0, 0, 1)); pa, pb = put(put(bolt(12, 28, "hex"), shift(14)), zp), put(put(bolt(14, 32, "flange"), shift(16)), zp)                    # shoulder screws: plain through the near ear, threaded in the far one
    return dict(tube=Proto(tube_), sf=Proto(sf, finish="machined"), re=Proto(re_, finish="machined"), rf=Proto(rf, finish="machined"), pad=Proto(pad, finish="machined"), pina=Proto(pa), pinb=Proto(pb))
def struts(out):
    p = strut_protos()
    for k, t in enumerate(L.T_STRUT):
        B = rx(t); S = B @ SM; o = lambda x, r: tuple(np.array([x, 0, 0]) + er(t) * r); i = f"{k + 1}"; a = lambda key, name, fn, mat, pr, M, ex, tc: out.append(Part(f"thrust_strut_{key}_{k + 1:02d}", f"{name} {i}", TS, fn, mat, p[pr], M, ex, tc)); q = f"_{k + 1:02d}"; s = "thrust_strut_"
        a("tube", "Thrust strut tube", "Carries the push of the rocket chambers forward to the body of the engine.", CF, "tube", tube_frame(t), o(0, 190), [s + "sleeve" + q, s + "eye" + q])
        a("sleeve", "Strut front sleeve", "Grips the carbon tube and holds the adjusting screw.", TI, "sf", S, o(-60, 190), [s + "tube" + q, s + "rodend" + q])
        a("rodend", "Strut adjusting eye", "Screws in or out to set the exact length of the strut, then locks with a nut.", ST, "re", S @ shift(S_F), o(-120, 190), [s + "sleeve" + q, s + "frontpin" + q, s + "foot" + q])
        a("eye", "Strut rear eye", "Joins the carbon tube to the thrust ring.", TI, "rf", S @ shift(SL), o(60, 190), [s + "tube" + q, s + "rearpin" + q])
        a("foot", "Strut front foot", "Bolts the strut to the back wall of the cooler casing.", ST, "pad", B, o(-190, 190), [s + "frontpin" + q])
        f = 0 if L.T_STRUT[k] % 60 < 30 else 180
        tp = lambda z: tuple(er(t) * 190 + et(t) * z * (1 if f == 0 else -1))
        a("frontpin", "Strut front pin", "Pins the strut to its front foot; it slides in from the side and screws into the far ear.", ST, "pina", B @ PM_A @ rx(f), tp(70), [s + "rodend" + q, s + "foot" + q])
        a("rearpin", "Strut rear pin", "Pins the strut to its lug on the thrust ring; it slides in from the side and screws into the far ear.", ST, "pinb", B @ PM_B @ rx(f), tp(70), [s + "eye" + q, "thrust_ring"])

# ------------------------------------------------------------------ links from the core to the plug bulkhead
XBK0, XBK1 = 3284.0, 3296.0
LK_A, LK_B = np.array([3116., 140, 0]), np.array([3256., 104, 0])
LKR = aim((0, 0, 0), LK_B - LK_A, (0, 0, 1))      # turn that lines pin holes up with the leaning rod
def links(out):
    """Fork-ended rod pinned to an eye screwed into the core's lug (front) and to an eye machined on the plug's front wall (rear). It leans inwards to leave room for the hydrogen inlet at r=150."""
    d2 = LK_A[0] - L.X_CORE1; v = LK_B - LK_A; ln = np.linalg.norm(v)
    front = cut(U(hull([Zc(9, -4, 4, 24), box((8, -8, -4), (12, 8, 4))]), rev([(10, 0), (10, 9), (13, 9), (14, 12), (d2 - 8, 12), (d2 - 8, 0)], 24), both(prism(ngon(14.5, 6), d2 - 9, d2), cyl(14, d2 - 9, d2, 24)), rev([(d2 - 1, 0), (d2 + 12, 0), (d2 + 12, 4), (d2 + 11, 4.93), (d2 - 1, 4.93)], 20)), put(Zc(4, -5, 5, 24), LKR))
    def fork(): return [hull([Zc(9, a, b, 24), box((13, -8, a), (22, 8, b))]) for a, b in ((-9, -4), (4, 9))] + [hull([box((17, -8, -9), (22, 8, 9)), cyl(8, 30, 32, 24)])]
    lk = U(fork(), put(U(fork()), shift(ln) @ np.diag([-1., -1, 1, 1])), rev([(30, 0), (30, 8), (44, 10), (ln / 2 - 9, 11), (ln / 2 - 8, 13), (ln / 2 + 8, 13), (ln / 2 + 9, 11), (ln - 44, 10), (ln - 30, 8), (ln - 30, 0)], 24))
    LM = aim(LK_A, v, (0, 0, 1)); lk = cut(lk, [Zc(2.2, -20, 20, 12, ln / 2)], [put(Zc(4, -10, 10, 24), Q) for Q in (eye(), shift(ln))])
    pf, pl, pp = Proto(front, finish="machined"), Proto(lk), Proto(put(put(bolt(8, 18, "hex"), shift(9)), aim((0, 0, 0), (0, 0, 1))))
    for k in range(6):
        t = 30 + 60 * k; B = rx(t); i = k + 1; o = lambda x, r, z=0: tuple(np.array([x, 0, 0]) + er(t) * r + et(t) * z)
        out.append(Part(f"thrust_link_eye_{i}", f"Core link eye {i}", TS, "Screws into the back of the turbine casing so that the centre of the engine can be steadied.", ST, pf, B @ shift(*LK_A) @ np.diag([-1., -1, 1, 1]), o(-60, 0), [f"thrust_link_rod_{i}"]))
        out.append(Part(f"thrust_link_rod_{i}", f"Core link {i}", TS, "Ties the turbine casing to the plug so that neither can shake against the other.", TI, pl, B @ LM, o(-10, 0), [f"thrust_link_eye_{i}", "thrust_plug_bulkhead"]))
        for e, (w, pt) in enumerate((("front", LK_A), ("rear", LK_B))): out.append(Part(f"thrust_link_{w}pin_{i}", f"Core link {w} pin {i}", TS, "Holds one end of the core link; it slides in from the side.", ST, pp, B @ shift(*pt) @ LKR, o(-10, 0, 45), [f"thrust_link_rod_{i}"]))

# ------------------------------------------------------------------ plug
TUBE_T = [15, 105, 195, 285]; R_IT = 60.0
def pocket(corners, ro, ri):
    """Triangular pocket cutter with its floor following the wall: corners (x, t); ro, ri = functions of x."""
    return hull(np.array([pol(x, f(x), t) for x, t in corners for f in (ro, ri)]))
def plug(out):
    n = NT; add = lambda *a, **k: out.append(Part(*a, **k)); solid = lambda d, xs=XS: skin([wall_ring(x, d) for x in xs])
    IN = skin([wall_ring(x, D_CU + D_JK) for x in XS])                                            # everything inside the jacket
    # ---- forward shell: nickel, isogrid milled inside, ledge for the bulkhead, flange at the rear
    xs = np.r_[3266, 3500, 3515, 3530, 3545, 3560]; ro = lambda x: float(r_ax(x)); body = skin([wall_ring(x, 0, R_SH) if x == 3266 else wall_ring(x, 0) for x in xs]); t_sh = 8.0
    front = rev([(3233, 280), (3233, 303), (3234, 304), (3240, 304), (3240, 292), (3248, 292), (3250.5, 286), (3266, R_SH), (3266, 270), (3240, 276)], n)
    lobes = [put(rev([(3233, 0), (3240, 0), (3240, 11.5), (3234, 11.5), (3233, 10.5)], 24), rx(30 * k) @ shift(0, 313)) for k in range(12)] + [rotx(box((3233, 296, -11.5), (3240, 313, 11.5)), 30 * k) for k in range(12)]
    cavity = rev([(3230, 276), (3250, 276), (3260, 279.3), (XBK1, 279.3), (XBK1, 262), (3304, 262), (3309, ro(3309) - t_sh), (3490, ro(3490) - t_sh), (3522, ro(3522) - 14), (3543, 231), (3550, 231), (3550, 217), (3561, 217), (3561, 0), (3230, 0)], n)
    ribs = [rotx(hull([box((3300, ro(3300) - 2, -2.5), (3301, ro(3300) + .5, 2.5)), box((3318, ro(3318) - 2, -1.5), (3319, ro(3318) + 4.0, 1.5)), box((3465, ro(3465) - 2, -1.5), (3466, ro(3465) + 4.0, 1.5))]), 30 * k) for k in range(12)]
    pk = []; nt, x0, x1, rows = 24, 3312.0, 3492.0, 6; h = (x1 - x0) / rows; dt = 360 / nt; f1 = lambda x: ro(x) - 2.6; f2 = lambda x: ro(x) - 14
    for i in range(rows):
        for j in range(nt):
            t = (j + (i % 2) * .5) * dt; a, b = x0 + h * i, x0 + h * (i + 1); e = 2.6; g = .5 - .13; pk += [pocket([(a + 1.2, t - dt * g), (a + 1.2, t + dt * g), (b - 5.0, t)], f1, f2), pocket([(b - 1.2, t + dt * (.5 - g)), (b - 1.2, t + dt * (.5 + g)), (a + 5.0, t + dt * .5)], f1, f2)]
    shell = cut(U(front, body, lobes, ribs, rev([(3498, 260), (3499, ro(3499) + 1.4), (3503, ro(3503) + 1.4), (3504, 260)], n)), cavity, pk, [put(cyl(25, 3230, 3240, 36), rx(30 * k + 15) @ shift(0, 321.5)) for k in range(12)], [put(cyl(3.3, 3230, 3245, 12), rx(30 * k) @ shift(0, 313)) for k in range(12)], [put(cyl(3.3, 3541, 3562, 12), rx(15 * k + 7.5) @ shift(0, 223)) for k in range(24)], [put(cyl(2.6, XBK1 - 1, 3310, 12), rx(15 * k + 7.5) @ shift(0, 271)) for k in range(24)])
    hs = lambda v: 430 + 330 * np.exp(-((v[:, 0] - 3575) / 60) ** 2) * (.45 + .55 * np.cos(np.radians(6 * ((np.degrees(np.arctan2(v[:, 2], v[:, 1])) - 15 + 15) % 30 - 15))) ** 2) - 120 * (np.hypot(v[:, 1], v[:, 2]) < r_ax(v[:, 0]) - 11)
    add("thrust_plug_shell", "Plug front shell", PN, "Carries the push on the plug forward into the thrust ring.", NI, Proto(biggest(shell), heat=hs, finish="machined"), None, (330, 0, 0), ["thrust_ring", "thrust_plug_bulkhead", "thrust_plug_manifold"])
    bp = Proto(bolt(6, 17, "flange"))
    for k in range(12): add(f"thrust_plug_bolt_{k + 1:02d}", f"Plug mounting bolt {k + 1}", PN, "Holds the plug to the thrust ring.", ST, bp, rx(30 * k) @ shift(3233, 313) @ np.diag([-1., 1, -1, 1]), (-60, *(er(30 * k)[1:] * 20)), ["thrust_plug_shell"])
    # ---- copper hot wall with milled channels
    IF = [wall_ring(x, D_CU) for x in XS]; cu = skin([wall_ring(x, 0) for x in XS], inner=IF); cx = np.r_[3572, XS[(XS > 3573) & (XS < 4133)], 4134.0]
    wd = lambda x: np.clip(.5 * 2 * np.pi * (r_ax(x) - 5) / NCH, 1.9, 7.5)
    def chan(t):
        R = []
        for x in cx:
            w = np.degrees(wd(x) / 2 / (r_ax(x) - 5)); hi = lambda q: float(np.interp(q % 360, np.r_[TT, 360], np.r_[r_out(x, TT), r_out(x, 0)]) - off(x, HOT)); lo = lambda q: float(r_out(x, q) - off(x, D_CU) - 1.2); R.append([pol(x, lo(t - w), t - w), pol(x, hi(t - w), t - w), pol(x, hi(t), t), pol(x, hi(t + w), t + w), pol(x, lo(t + w), t + w)])
        return skin(R)
    rb_ = float(r_ax(4150.) - off(4150., D_CU)); cu = cut(cu, cyl(rb_ + .0, 4146, 4151, n), [rotx(c, 30 * k) for c in [chan(360 / NCH * j) for j in range(NCH // 12)] for k in range(12)])
    add("thrust_plug_wall", "Plug copper wall", PN, "Turns the twelve round jets into one and is pushed forward by them, while hydrogen that is far cooler than the flame runs in channels inside it.", CU, Proto(cu, heat=heat_plug, finish="machined"), None, (560, 0, 0), ["thrust_plug_jacket"])
    # ---- nickel jacket
    fl = cut(both(rev([(4106, 40), (4146, 40), (4146, 120), (4106, 120)], n), IN), rev([(4100, 0), (4133, 0), (4133, float(r_ax(4133)) - 10.5), (4139, 69), (4147, 69), (4147, 0)], n), rev([(4100, 0), (4133, 0), (4133, float(r_ax(4133)) - 10.2), (4100, 200)], n))
    jk = cut(skin(IF, inner=[wall_ring(x, D_CU + D_JK) for x in XS]), [])
    bead = [both(rev([(x - 5, 60), (x + 5, 60), (x + 5, 300), (x - 5, 300)], n), IN) - skin([wall_ring(q, D_CU + D_JK + 2.2) for q in (x - 6, x + 6)]) for x in (3830, 3915, 4060)]
    sl = [rotx(box((a, r0, -w), (b, r1, w)), 360 / NCH * j) for j in range(NCH) for a, b, r0, r1, w in ((3581, 3595, float(r_ax(3590)) - 30, float(r_ax(3590)) - 3.4, 2.4), (4117, 4129, float(r_ax(4123)) - 13, float(r_ax(4123)) - 5, 1.1))]
    jk = cut(U(jk, fl, bead), sl)
    jk = cut(jk, [put(cyl(2.1, 4134, 4147, 12), rx(22.5 * k) @ shift(0, 74)) for k in range(16)], skin([wall_ring(x, 0) for x in XS], inner=IF), tube(200, 1, 4146, 4151, n))
    add("thrust_plug_jacket", "Plug strength jacket", PN, "Closes the cooling channels and gives the soft copper wall its strength.", NI, Proto(biggest(jk), finish="machined"), None, (450, 0, 0), ["thrust_plug_wall", "thrust_plug_manifold"])
    cr = U(tube(229, 217.5, 3544.5 + .5, 3550, 96), [put(bolt(6, 22, "flange", False), rx(15 * k + 7.5) @ shift(3545, 223) @ np.diag([-1., 1, -1, 1])) for k in range(24)])
    add("thrust_plug_screws", "Plug joint screw ring", PN, "One ring of screws that joins the copper-walled half of the plug to its front shell.", ST, Proto(cr), None, (390, 0, 0), ["thrust_plug_shell"])
    # ---- manifold ring under the jacket, distributor and feed legs
    rm = 206.0; man = U(rev([(3572, 200), (3575, 196), (3596, 190), (3606, 190), (3610, 194), (3611, 200), (3611, 260), (3572, 260)], n), rev([(3560, 217), (3573, 213), (3573, 234), (3568, 236), (3568, 260), (3560, 260)], n), rev([(3565, 217), (3573, 210), (3573, 218), (3565, 218)], n))
    man = cut(man, rev([(3576, 202), (3578, 199.5), (3597, 194), (3604, 194), (3607, 198), (3607, 270), (3576, 270)], n)); stub = put(rev([(3565, 0), (3577, 0), (3577, 11), (3570, 11), (3568, 9.5), (3565, 9.5)], 24), shift(0, rm))
    man = cut(both(U(man, both(U(ring(stub, 6)), cyl(230, 3560, 3576, n))), IN), ring(put(cyl(6.5, 3560, 3578, 24), shift(0, rm)), 6), [put(cyl(3.1, 3559, 3569, 12), rx(15 * k + 7.5) @ shift(0, 223)) for k in range(24)])
    add("thrust_plug_manifold", "Plug hydrogen ring", PN, "Shares the cooling hydrogen evenly between all the cooling channels of the plug.", NI6, Proto(biggest(man), finish="machined"), None, (370, 0, 0), ["thrust_plug_jacket"])
    XD, RD = 3400.0, 150.0; pi = L.P["PLUG_H2_IN"]; q0 = pi["pos"]; ta = np.arange(72) * 5.0; tp = pol; tc = np.array([pol(XD, RD, 330 + q) for q in ta]); tr = 11.2 + 3.8 * (.5 + .5 * np.cos(ta * D2R)); o_tor = sweep(tc, tr, 0, 24, True); i_tor = sweep(tc, tr - 2.2, 0, 24, True); B5 = rx(330) @ shift(0, RD)
    pipe_o = put(cyl(13, 3270, XD, 36), B5); pipe_i = put(cyl(11, 3269, XD, 36), B5)
    dist = cut(U(o_tor, pipe_o, put(weld(14, XD - 13.4, 3, 1.5, 36), B5), put(rev([(XBK1, 0), (XBK1 + 5, 0), (XBK1 + 5, 19), (XBK1 + 4, 20), (XBK1, 20)], 36), B5), [put(rev([(XD + 8, 0), (XD + 22, 0), (XD + 22, 8), (XD + 18, 9.5), (XD + 14, 12), (XD + 8, 13)], 24), rx(60 * k) @ shift(0, RD)) for k in range(6)]), i_tor, pipe_i, [put(cyl(6.5, XD, XD + 23, 24), rx(60 * k) @ shift(0, RD)) for k in range(6)])
    add("thrust_plug_distributor", "Plug hydrogen inlet", PN, "Brings the cooling hydrogen into the plug and splits it six ways.", NI6, Proto(dist), None, (130, 0, 0), ["thrust_plug_bulkhead"])
    P = smooth([(XD + 22, RD, 0), (XD + 38, RD, 0), (3500, 176, 14), (3548, rm, 0), (3565, rm, 0)], 7); P[:, 2] *= 1; P[0], P[1] = (XD + 22, RD, 0), (XD + 26, RD, 0); P[-1], P[-2] = (3565, rm, 0), (3561, rm, 0); leg = Proto(sweep(P, 8, 6.5, 24))
    for k in range(6): add(f"thrust_plug_leg_{k + 1}", f"Plug hydrogen branch {k + 1}", PN, "Carries hydrogen from the inlet out to the ring under the copper wall.", NI6, leg, rx(60 * k), (250, 0, 0), ["thrust_plug_distributor", "thrust_plug_manifold"])
    # ---- bulkhead
    rR = 279.3; bk = U(rev([(3290, 24), (3294, 24), (3294, 268), (3290, 268)], 144), rev([(XBK0, 262), (XBK1 - .01, 262), (XBK1, 262), (XBK1, rR), (XBK0 + 1, rR), (XBK0, rR - 1)], n), rev([(XBK0, 24), (XBK1, 24), (XBK1, 44), (XBK0 + 5, 48), (XBK0, 46)], 72), rev([(XBK0 + 1, 178), (3292, 175), (3292, 185), (XBK0 + 1, 182)], 96))
    rb = [rotx(hull([box((XBK0 + .5, 40, -2.2), (3292, 266, 2.2)), box((3291, 40, -3.2), (3292, 266, 3.2))]), 15 * k + 7.5) for k in range(24)]
    bos = [put(rev([(XBK0, 0), (XBK1, 0), (XBK1, 14), (3290, 17), (XBK0, 15)], 24), rx(30 + 60 * k) @ shift(0, 104)) for k in range(6)] + [rotx(q, 30 + 60 * k) for k in range(6) for q in (hull([Zc(9, -4, 4, 24, LK_B[0], LK_B[1]), box((3264, 95, -4), (3268, 113, 4))]), hull([box((3264, 95, -4), (3268, 113, 4)), box((3283, 91, -7), (3285, 117, 7))]))] + [put(rev([(XBK0, 0), (XBK1, 0), (XBK1, 21), (3289, 21), (XBK0, 17)], 36), B5)] + [put(rev([(XBK0, 0), (XBK1, 0), (XBK1, 7), (XBK0, 7)], 24), rx(t) @ shift(0, R_IT)) for t in TUBE_T]
    lh = [put(cyl(r, 3280, 3300, 24), rx(15 * k + o) @ shift(0, rc)) for k in range(24) for rc, r, o in ((226, 20, 0), (158, 11, 0)) if not (rc == 158 and abs(15 * k - 330) < 20)] + [put(cyl(8, 3280, 3300, 16), rx(60 * k + d) @ shift(0, 118)) for k in range(6) for d in (0,)]
    scr = [put(bolt(5, 12, "cap"), rx(15 * k + 7.5) @ shift(XBK0, 271) @ np.diag([-1., 1, -1, 1])) for k in range(24)]
    bk = cut(U(bk, rb, bos), lh, [put(Zc(4, -6, 6, 24), rx(30 + 60 * k) @ shift(*LK_B) @ LKR) for k in range(6)], pipe_o, [put(cyl(3, 3270, 3310, 12), rx(t) @ shift(0, R_IT)) for t in TUBE_T]); bk0 = biggest(bk).simplify(.5); bk = U(bk, scr, [put(bolt(5, 16.5, "cap"), rx(45 * k + 22.5) @ shift(XBK0, 38) @ np.diag([-1., 1, -1, 1])) for k in range(8)])
    add("thrust_plug_bulkhead", "Plug front wall", PN, "Stiffens the front of the plug and holds the pipes and links that pass through it.", TI, Proto(biggest(bk), light=bk0, finish="machined"), None, (60, 0, 0), ["thrust_plug_shell", "thrust_plug_centre_tube"])
    # ---- centre tube, frames, spiders
    ct = cut(U(rev([(XBK1, 23), (XBK1, 44), (XBK1 + 5, 44), (XBK1 + 7, 32), (XBK1 + 22, 26), (4146, 26), (4146, 14), (4136, 14), (4124, 23)], 72), []), [put(cyl(2.6, 3290, 3302, 12), rx(45 * k + 22.5) @ shift(0, 38)) for k in range(8)], [put(cyl(5, 20, 30, 24), rx(60 * k) @ aim((x, 0, 0), (0, 1, 0))) for k in range(6) for x in (3340, 3460, 3580, 3820)], [put(cyl(1.6, 4134, 4147, 12), rx(45 * k) @ shift(0, 20.5)) for k in range(8)])
    add("thrust_plug_centre_tube", "Plug centre tube", PN, "Runs down the middle of the plug and keeps the base from pushing in or out.", TI, Proto(ct, finish="machined"), None, (190, 0, 0), ["thrust_plug_bulkhead", "thrust_plug_base"])
    itube = put(cyl(3, 3200, 4200, 12), shift(0, R_IT)); its = [rotx(itube, t) for t in TUBE_T]
    def frame(x, depth, nh, spider):
        R = float(r_ax(x)) - 9.0; dp_ = depth + (FL if x < 3800 else 4); depth = dp_; m = [rev([(x - 1.5, R - depth), (x + 1.5, R - depth), (x + 1.5, R + 12), (x - 1.5, R + 12)], n), rev([(x - 5, R - 6), (x + 9, R - 6), (x + 9, R + 20), (x - 5, R + 20)], n), rev([(x - 5, R - depth - 2), (x + 5, R - depth - 2), (x + 5, R - depth + 1.5), (x - 5, R - depth + 1.5)], 96)]
        H = [put(cyl(depth * .23, x - 5, x + 5, 12), rx(360 * (k + .5) / nh) @ shift(0, R - depth * .55)) for k in range(nh)]
        if spider:
            r1 = R - depth; rh = 68 if r1 > 90 else 0
            m += [rev([(x - 12, 26), (x + 12, 26), (x + 12, 30), (x + 5, 33), (x - 5, 33), (x - 12, 30)], 72), rev([(x - 1.5, 30), (x + 1.5, 30), (x + 1.5, 70), (x - 1.5, 70)], 72), rev([(x - 5, 66), (x + 5, 66), (x + 5, 70), (x - 5, 70)], 72)]
            for k in range(6):
                a = 30 + 60 * k; m += [rotx(hull([box((x - 1.5, 30, -17), (x + 1.5, 31, 17)), box((x - 1.5, r1, -8), (x + 1.5, r1 + 1, 8))]), a), rotx(hull([box((x - 8, 28, -1.5), (x + 8, 30, 1.5)), box((x - 5, r1 - 1, -1.5), (x + 5, r1 + 1, 1.5))]), a)]
                H += [put(cyl(rr, x - 5, x + 1.6, 16), rx(a) @ shift(0, rc, s * zz)) for s in (-1, 1) for rc, rr, zz in (((90, 4.2, 7.5), (108, 3.6, 7)) if r1 > 120 else ())]
            H += [put(cyl(5.5, x - 3, x + 3, 16), rx(60 * k) @ shift(0, 49)) for k in range(6)]
        R_ = cut(both(U(m), IN), H, its if spider else [], cyl(26, x - 20, x + 20, 72) if spider else []); return cut(R_, jk)
    for i, (x, dp, nh, sp) in enumerate([(3650, 26, 30, 0), (3705, 34, 24, 1), (3780, 22, 24, 0), (3870, 24, 18, 1), (3985, 18, 18, 0)]):
        add(f"thrust_plug_frame_{i + 1}", f"Plug {'spoked frame' if sp else 'ring frame'} {i + 1}", PN, "Keeps the plug wall round and ties it to the centre tube." if sp else "A hoop inside the plug that keeps its wall round under pressure.", TI, Proto(biggest(frame(x, dp, nh, sp)), finish="machined"), None, (330 + 45 * i, 0, 0), ["thrust_plug_jacket"] + (["thrust_plug_centre_tube"] if sp else []))
    # ---- base plenum
    xr = 4110.; dr = both(U(rev([(4106, 40), (4116, 40), (4116, 120), (4106, 120)], n)), IN); r_d = float(r_ax(xr)) - 10
    dish = cut(U(both(rev([(4106, r_d - 6), (4116, r_d - 6), (4116, 140), (4106, 140)], n), IN), rev([(4107, r_d - 3), (4094, r_d - 16), (4086, r_d - 30), (4084, 38), (4082, 31), (4074, 29), (4074, 26), (4096, 26), (4096, 29), (4090, 33), (4089, r_d - 32), (4097, r_d - 19), (4112, r_d - 5)], n), [put(rev([(4084, 0), (4095, 0), (4095, 6), (4084, 6)], 12), rx(t) @ shift(0, R_IT)) for t in TUBE_T]), its, jk)
    add("thrust_plug_dish", "Plug base chamber wall", PN, "Collects the hydrogen after it has cooled the wall and spreads it behind the base plate.", NI6, Proto(biggest(dish)), None, (640, 0, 0), ["thrust_plug_jacket", "thrust_plug_centre_tube"])
    # ---- perforated base plate: sunflower pattern
    gold = 180 * (3 - 5 ** .5); H = []; tb = np.array([[R_IT * np.cos(t * D2R), R_IT * np.sin(t * D2R)] for t in TUBE_T])
    for k in range(1, 900):
        r, t = 2.93 * np.sqrt(k), k * gold; p = np.array([r * np.cos(t * D2R), r * np.sin(t * D2R)])
        if 31 < r < 67.0 and np.linalg.norm(tb - p, axis=1).min() > 6.8: H.append(p)
    rp = rev([(4146, 14), (4150, 14), (4150, 120), (4146, 120)], n); rp = both(rp, cyl(rb_, 4140, 4151, n))
    mkplate = lambda nh: cut(U(rp, [put(rev([(4141, 3), (4147, 3), (4147, 5.6), (4141, 4.6)], 12), rx(t) @ shift(0, R_IT)) for t in TUBE_T]), its, prism(CrossSection([ngon(1.55 if nh == 8 else 1.65, nh) + p for p in H]), 4140, 4155), [put(cyl(1.6, 4140, 4155, 12), rx(45 * k) @ shift(0, 20.5)) for k in range(8)])
    mkp = lambda nh: U(mkplate(nh), [put(bolt(4, 10, "cap"), rx(22.5 * k) @ shift(4150, 74)) for k in range(16)]); plate = mkp(8)
    hb = lambda v: 560 + 170 * sm((np.hypot(v[:, 1], v[:, 2]) - 30) / 50) + 30 * np.cos(np.radians(12 * np.degrees(np.arctan2(v[:, 2], v[:, 1])) - 180)) - 200 * (v[:, 0] < 4149)
    add("thrust_plug_base", "Plug base plate", PN, f"Lets the used cooling hydrogen seep out through {len(H)} small holes to fill the space behind the plug.", NI, Proto(plate, light=mkp(5), heat=hb, finish="machined"), None, (760, 0, 0), ["thrust_plug_jacket", "thrust_plug_wall", "thrust_plug_centre_tube"])
    cv = U(cut(rev([(4150, 0), (4153, 0), (4153, 12), (4155.5, 13), (4155.5, 15), (4153, 16.5), (4153, 24), (4152, 26.5), (4150, 26.5)], 72), [put(cyl(1.6, 4149, 4156, 12), rx(45 * k + 22.5) @ shift(0, 8.5)) for k in range(0)]), rev([(4140, 0), (4150.5, 0), (4150.5, 14), (4141, 14), (4140, 13)], 72), [put(put(bolt(3, 13, "cap", False), np.eye(4)), rx(45 * k) @ shift(4153, 20.5)) for k in range(8)], prism(ngon(7, 6), 4152, 4157), rev([(4156, 0), (4163, 0), (4161, 3), (4156, 4)], 24))
    add("thrust_plug_cover", "Plug access cover", PN, "Comes off so that the inside of the plug can be looked at.", NI, Proto(cv, finish="machined"), None, (840, 0, 0), ["thrust_plug_base"])
    ip = Proto(U(tube(3, 1.6, 3262, 4150, 12), put(tube(6.5, 1.6, 0, 6, 6), shift(3278)), put(rev([(3264, 1.6), (3276, 1.6), (3276, 5), (3272, 5.4), (3265, 5.4), (3264, 4.6)], 12), eye())))
    for k, t in enumerate(TUBE_T): add(f"thrust_plug_probe_{k + 1}", f"Plug sensing tube {k + 1}", PN, "Lets instruments at the front feel the pressure behind the plug.", NI6, ip, rx(t) @ shift(0, R_IT), (240, *(er(t)[1:] * 25)), ["thrust_plug_bulkhead", "thrust_plug_base", "thrust_plug_dish"])

def _lighten(out):
    """Coarser twins of the heavy shapes for the web model only (checks and pictures use the full shapes)."""
    done = set()
    for p in out:
        q = p.proto
        if id(q) in done: continue
        done.add(id(q)); n0 = q.solid.num_tri()
        if n0 > 2500 and q.light is None:
            m = q.solid.simplify(.5 if "shell" in p.id else .2 if q.heat else .6)
            if m.status() == m3.Error.NoError and len([b for b in m.decompose() if abs(b.volume()) > 1e-3]) == 1 and abs(m.volume() / q.solid.volume() - 1) < .01: q.light = m
    return out
def build():
    out = [Part("thrust_ring", "Thrust ring", TS, "Holds all twelve rocket chambers and gathers their push.", TI, Proto(ring_solid(), light=ring_solid(True).simplify(.7), finish="machined"), None, (0, 0, 0), ["thrust_plug_shell"])]
    struts(out); links(out); plug(out); return _lighten(out)

def why():
    """Reasons for the public. Dimensions are read from the variables above."""
    A = lambda o, frm, on, bench="": dict(order=o, arrives_from=frm, seats_on=on, bench=bench); TB, PB, SB = "thrust block", "plug", "strut"; n12 = len(L.T_STRUT)
    e = lambda match, purpose, fits, why_, rej, mat, dim, cond, asm: dict(match=match, purpose=purpose, how_it_fits=fits, why_this_design=why_, rejected=[dict(option=a, why_not=b) for a, b in rej], material_why=mat, dimensions=dim, conditions_wanted=cond, assembly=asm)
    steel, ti, ni = "Fastener steel keeps its strength when warm and does not rust.", "Titanium gives the strength needed for about half the weight of steel, and this part stays cool.", "Nickel alloy keeps its strength when hot, and it can be welded."
    return {
     "thrust_ring": e("^thrust_ring$", "Gathers the push of twelve rocket chambers and hands it to twelve struts.", "The chambers bolt to its rear face, the struts are pinned to its ears and the plug bolts to its front face. Without it the chambers would push on nothing.",
        "Deep ribs run between the chambers, where there is room, and metal is cut away wherever the load does not pass. Each seat is tilted so that every chamber points at the plug.", [("A plain thick plate", "It would be much heavier and would still bend more than a ribbed ring."), ("Tilted wedges under each chamber", "Twelve more joints and parts; tilting the seat itself needs none.")], ti,
        dict(thickness_mm=L.X_TR1 - L.X_TR0, inner_radius_mm=L.R_TR_IN, outer_radius_mm=L.R_TR_OUT, seat_bore_mm=2 * L.R_SEAT, count=L.N_CH), ["load", "temperature"], A(15, "bench", [], TB)),
     "strut_tube": e("^thrust_strut_tube_", "Carries the push forward past the pumps and the turbine.", "Bonded into a metal fitting at each end. Without the struts the push would have to go through the turbine casing.", "Pinned straight struts only feel push or pull, so a light hollow tube is enough. Each pair stands close beside a pump or heat exchanger, which can hang from it.",
        [("One closed thrust cone", "It would hide the pumps and stop anyone reaching them."), ("Titanium tube", "It would also work; carbon fibre is lighter for the same stiffness and this place is far from the flames.")], "Carbon fibre is very stiff along its length for little weight.", dict(outer_radius_mm=L.R_STRUT, wall_mm=3.0, length_mm=round(SL - 62 - S_F - 74, 1), bond_line_mm=GLUE, count=n12), ["load"], A(17, "outward", ["thrust_strut_foot", "thrust_ring"], SB)),
     "strut_sleeve": e("^thrust_strut_sleeve_", "Grips the front end of the carbon tube.", "It holds the tube inside and outside and takes the thread of the adjusting eye.", "The tube is held between an outer sleeve and an inner spigot, so the bond is loaded on both faces.", [("Threading the carbon tube", "Threads cut the fibres that carry the load.")], ti, dict(largest_radius_mm=22.0, bond_line_mm=GLUE, count=n12), ["load"], A(19, "local -x", ["thrust_strut_tube"], SB)),
     "strut_rodend": e("^thrust_strut_rodend_", "Sets the exact length of the strut.", "It screws into the sleeve and is pinned to the foot. Without it small errors in length would twist the ring.", "A lock nut holds the setting.", [("Fixed-length struts", "Twelve fixed lengths would never all fit at once without strain."), ("A swivel ball in the eye", "We drew one first; it could not be put into a one-piece eye, so a plain eye replaced it.")], steel, dict(eye_radius_mm=20.0, pin_mm=12, count=n12), ["load"], A(20, "local -x", ["thrust_strut_sleeve"], SB)),
     "strut_eye": e("^thrust_strut_eye_", "Joins the rear end of the tube to the ring.", "Its eye sits between two ears of the thrust ring and turns on a pin.", "Eye and sleeve are one piece because one adjustable end per strut is enough. It is slimmer than the front sleeve to pass the fuel gas ring.", [("Adjustable at both ends", "Another thread and nut that could work loose, for no gain.")], ti, dict(eye_radius_mm=17.0, pin_mm=14, count=n12), ["load"], A(18, "local +x", ["thrust_strut_tube"], SB)),
     "strut_foot": e("^thrust_strut_foot_", "Fixes the strut to the rear wall of the cooler casing.", "Four bolts clamp it to the wall; its two ears hold the pin.", "A wide foot spreads the load over a thin wall; cut-outs between the bolts save weight.", [("Ears machined on the big wall itself", "A damaged ear would then scrap the largest titanium part of the engine.")], steel, dict(bolts=4, bolt_mm=8, bolt_circle_mm=44, count=n12), ["load"], A(24, "+x", ["cool_rear_bulkhead"])),
     "strut_pins": e("^thrust_strut_(front|rear)pin_", "Holds each end of a strut.", "It passes one ear and the eye, then screws into the far ear.", "One piece that slides in from the side, even with little room behind it.", [("Pin with a loose nut", "There is little room behind the ears to hold a nut, and a pin with a fixed nut could not be put in.")], steel, dict(front_mm=12, rear_mm=14, count=2 * n12), ["load"], A(25, "sideways", ["thrust_strut_foot", "thrust_ring"])),
     "link_rod": e("^thrust_link_rod_", "Steadies the turbine casing against the plug.", "Pinned to an eye on the core and to one on the plug's front wall.", "The rods lean inward so that the plug's hydrogen pipe can pass outside them.", [("Six straight rods parallel to the axis", "One of them would run through the hydrogen pipe, which sits only 10 mm further out.")], ti, dict(largest_radius_mm=13.0, length_mm=round(float(np.linalg.norm(LK_B - LK_A)), 1), count=6), ["load", "temperature"], A(22, "outward", ["thrust_link_eye"])),
     "link_eye": e("^thrust_link_eye_", "Gives each link a joint on the core.", "Screwed into a lug at the back of the turbine casing.", "A separate eye can be replaced without touching the casing.", [("A bent one-piece rod", "A bend in a rod that is pushed and pulled makes it weak.")], steel, dict(thread_mm=10, count=6), ["load", "temperature"], A(21, "+x", ["core_end_plate"])),
     "link_pins": e("^thrust_link_(front|rear)pin_", "Holds each end of a core link.", "Slides through fork and eye from the side and screws into the far fork leg.", "The same pin fits all twelve joints.", [("Rivets", "The plug could then not be taken off again.")], steel, dict(pin_mm=8, count=12), ["load"], A(23, "sideways", ["thrust_link_rod"])),
     "plug_shell": e("^thrust_plug_shell$", "Carries the push on the plug forward.", "Bolted to the thrust ring in front and to the hydrogen ring behind.", "Triangular pockets are milled inside: the ribs that stay keep the thin wall from buckling. Outside it is smooth, because the chambers sit close to it.", [("Ribs on the outside", "They would touch the chambers: there are only a few millimetres of space.")], ni, dict(skin_mm=2.6, rib_height_mm=5.4, front_radius_mm=R_SH, rear_radius_mm=L.R_PLUG0), ["load", "temperature"], A(6, "-x", ["thrust_plug_manifold"], PB)),
     "plug_bolts": e("^thrust_plug_bolt_", "Clamp the plug to the thrust ring.", "They sit between the chambers, where the ring is widest.", "Twelve equal bolts in twelve equal gaps.", [("Welding", "The plug must come off for repair.")], steel, dict(bolt_mm=6, count=12), ["load"], A(16, "-x", ["thrust_plug_shell"], TB)),
     "plug_wall": e("^thrust_plug_wall$", "Guides twelve round jets into one and takes their push.", "Slides over the strength jacket from the narrow end. Without it the gas would spread sideways and its push would be lost.", f"The curve follows Angelino's published method of 1964 between the two end sizes. {L.N_CH} shallow scallops receive the round jets. {NCH} channels are cut into the back of the wall, leaving {HOT:g} mm of copper to the flame.",
        [("A plain round plug", "Each round jet would strike a bulge; the scallops spread it more gently."), ("Uncooled ceramic wall", "Simpler, but a ceramic this large is hard to join to metal, and the hydrogen is there anyway."), ("120 channels", "We drew 120 first; near the base the ribs between them were about 2 mm, so 96 wider ones were chosen.")], "This copper alloy passes heat to the hydrogen quickly and stays strong when hot.", dict(wall_mm=D_CU, hot_wall_mm=HOT, channel_depth_mm=D_CU - HOT, count=NCH, scallop_depth_mm=FL, base_radius_mm=L.R_PLUG1), ["temperature", "pressure", "load"], A(4, "+x", ["thrust_plug_jacket"], PB)),
     "plug_jacket": e("^thrust_plug_jacket$", "Closes the back of the cooling channels.", "Sits inside the copper wall; the ring frames press against its inside.", "Slots at both ends let the hydrogen in and out of every channel.", [("Thicker copper and no jacket", "Copper is heavy and weaker; it would need far more metal.")], ni, dict(wall_mm=D_JK, slots=2 * NCH), ["pressure", "load", "temperature"], A(1, "bench", [], PB)),
     "plug_manifold": e("^thrust_plug_manifold$", "Feeds all the channels alike.", "Fits inside the front of the jacket and is the flange for the joint to the front shell.", "A roomy ring keeps the pressure even all the way round.", [("One pipe per group of channels", "Many more joints inside a closed space.")], ni, dict(wall_mm=4.0, inlets=6, outlets=NCH), ["pressure", "temperature"], A(5, "-x", ["thrust_plug_jacket"], PB)),
     "plug_screws": e("^thrust_plug_screws$", "Joins the two halves of the plug.", "The screws pass the shell's flange into the hydrogen ring.", "They sit inside, out of the hot gas, on one common washer ring.", [("Screws from outside", "Their heads would stand in the flame.")], steel, dict(bolt_mm=6, count=24), ["load", "temperature"], A(7, "-x", ["thrust_plug_shell"], PB)),
     "plug_distributor": e("^thrust_plug_distributor$", "Takes hydrogen in and splits it six ways.", "Its inlet passes the front wall; six stubs lead to the branches.", "The ring gets narrower away from the inlet, because less hydrogen is left to carry.", [("A ring of constant size", "The far side would be larger than it needs to be.")], ni, dict(inlet_bore_mm=2 * L.P["PLUG_H2_IN"]["ri"], count=1), ["pressure", "temperature", "speed"], A(10, "-x", ["thrust_plug_leg"], PB)),
     "plug_leg": e("^thrust_plug_leg_", "Carry hydrogen out to the ring under the copper wall.", "Welded to a stub at each end.", "Their double bend can flex as the hot wall grows more than the pipe.", [("Straight pipes", "They would pull at their welds each time the engine heats up.")], ni, dict(bore_mm=13.0, wall_mm=1.5, count=6), ["pressure", "temperature"], A(9, "-x", ["thrust_plug_manifold"], PB)),
     "plug_bulkhead": e("^thrust_plug_bulkhead$", "Keeps the front of the plug round and carries the links and pipes.", "Screwed to a ledge in the front shell and to the centre tube.", "Large holes save weight and let the space inside breathe.", [("A closed wall", "It would trap gas inside the plug as the engine climbs.")], ti, dict(web_mm=4.0, ribs=24, screws=32), ["load", "temperature"], A(11, "-x", ["thrust_plug_shell", "thrust_plug_centre_tube"], PB)),
     "plug_centre_tube": e("^thrust_plug_centre_tube$", "Ties the base of the plug to its front wall.", "Runs through the hubs of both spoked frames.", "A tube on the axis is the shortest path for the pressure on the base.", [("No tube, thicker base", "The base would bow like a drum skin.")], ti, dict(outer_radius_mm=26.0, wall_mm=3.0), ["load"], A(8, "-x", ["thrust_plug_frame"], PB)),
     "plug_frames": e("^thrust_plug_frame_", "Keep the thin wall round.", "Each is cut to the scalloped inside of the jacket and slides in from the wide end until it wedges.", "Two of the five have spokes to the centre tube; the others are light hoops.", [("One long ribbed liner", "It could not be fitted to a wall that is scalloped at one end and round at the other.")], ti, dict(web_mm=3.0, count=5), ["load"], A(3, "-x", ["thrust_plug_jacket"], PB)),
     "plug_dish": e("^thrust_plug_dish$", "Closes a small chamber behind the base plate.", "Its rim touches the jacket and its hub the centre tube.", "A dished wall holds pressure with less metal than a flat one.", [("A flat wall", "It would have to be thicker.")], ni, dict(wall_mm=3.0), ["pressure", "temperature"], A(2, "-x", ["thrust_plug_jacket"], PB)),
     "plug_base": e("^thrust_plug_base$", "Lets the used hydrogen out behind the plug.", "Screwed to the end of the jacket.", "The plug is cut short, because its long tip would add much weight and little push. Gas bled through the small holes fills the space that is left. The holes follow a sunflower pattern, which spaces them evenly on a round plate.", [("A full pointed tip", "Long, heavy and hard to cool."), ("One central outlet", "The hydrogen would leave as a jet instead of filling the whole base.")], ni, dict(hole_mm=3.1, thickness_mm=4.0, screws=16), ["pressure", "temperature"], A(12, "+x", ["thrust_plug_jacket"], PB)),
     "plug_cover": e("^thrust_plug_cover$", "Opens the way into the centre tube.", "Eight small screws hold it to the base plate and tube.", "A camera can go up the tube and look out through its side holes.", [("No cover", "The plug would have to be cut open to be inspected.")], ni, dict(radius_mm=26.5, screws=8), ["temperature"], A(13, "+x", ["thrust_plug_base"], PB)),
     "plug_probe": e("^thrust_plug_probe_", "Bring the pressure at the base to the instruments.", "Pass through the front wall, both spoked frames and the base plate.", "Straight tubes can be pushed in from the front and cleaned with a wire.", [("Sensors in the base plate", "They would sit in the hottest place and need cables through the hydrogen.")], ni, dict(outer_radius_mm=3.0, bore_mm=3.2, count=len(TUBE_T)), ["pressure", "temperature"], A(14, "-x", ["thrust_plug_bulkhead"], PB)),
    }
if __name__ == "__main__":
    import json, os
    from common import ROOT
    json.dump(why(), open(f"{ROOT}/src/why/thrust.json", "w"), indent=1)
