"""Rocket chambers: 12 identical regeneratively cooled chambers, their injectors, and the four ring manifolds that feed them.
Local frame of a chamber (layout.chamber_frame): +X along the jet, origin on the injector face. Local angle a: y=r cos a, z=r sin a; a=0 points away from the engine axis, a=180 towards it."""
import numpy as np
import layout as L
from cad import *
from common import Part

G = "Rocket chambers"
NI, N625, CU, SS, BR = "Nickel alloy (Inconel 718)", "Nickel alloy (Inconel 625)", "Copper alloy (GRCop-42)", "Stainless steel 321", "Bronze"
TI, A286, NB = "Titanium 6Al-4V", "Steel A286 (fasteners)", "Niobium alloy C-103"
C0 = L.chamber_frame(0); INV = np.linalg.inv(C0)
# ---------------------------------------------------------------- design variables (why() reads these)
NC = 120                                     # facets of liner and jacket (same for both, so the round faces match)
HOTWALL = 0.8                                # copper between fire and hydrogen
CH_DEPTH, CH_DEPTH_WIDE = 1.5, 3.0           # depth of a cooling channel at the throat, and in the wide part of the chamber
N_PITCH, SKIP = 88, (22, 66); N_CHAN = N_PITCH - len(SKIP)
X_JOINT = 234.0; X_CH0, X_CH1 = 9.5, 224.0   # liner/skirt joint; cooling channels from .. to
JK, SK = 2.5, 2.0                            # jacket wall, skirt wall
ELEM = [(6, 11.5, 0.0), (12, 21.0, 15.0), (18, 30.0, 5.0)]; N_ELEM = sum(e[0] for e in ELEM)
POST_R, POST_B, SLV_I, SLV_O = 2.6, 1.1, 3.4, 4.3     # oxygen post outside and bore radius; fuel sleeve bore and outside radius
IG_R, IG_B = 4.5, 2.6                        # igniter guide tube
R_CORE, R_COREO = 34.5, 37.5                 # fuel cavity radius and outside of its wall
X_F0, X_F1, X_GK = -26.0, -17.0, -16.0       # mounting flange front face, its rear face, rear face of the seal
N_H2, R_H2, D_H2 = 11, 55.0, 4.6             # 11 hydrogen crossings
N_SLOT = 16                                  # air slots round the injector face
A_FUEL, A_LOX, A_AIR, A_IGN = -28.0, 105.0, 180.0, 276.0
FU_B, FU_O, LX_B, LX_O, AR_B, AR_O = 11.5, 13.3, 7.5, 9.5, 19.5, 21.5      # bore and outside radius of the three inlets

def loc(x, r, a): return pol(x, r, a)
def herm(x, x0, r0, s0, x1, r1, s1): h = x1 - x0; t = (x - x0) / h; return (2*t**3 - 3*t**2 + 1)*r0 + (t**3 - 2*t**2 + t)*h*s0 + (-2*t**3 + 3*t**2)*r1 + (t**3 - t**2)*h*s1
def r_in(x):
    x = np.asarray(x, float)
    return np.select([x <= 106, x <= L.L_THROAT, x <= 196], [np.full_like(x, L.CH_RI), herm(x, 106, L.CH_RI, 0, L.L_THROAT, L.CH_RT, 0), herm(x, L.L_THROAT, L.CH_RT, 0, 196, 27.1, .40)], herm(x, 196, 27.1, .40, L.L_EXIT, L.CH_RE, .13))
def depth(x): return CH_DEPTH + (CH_DEPTH_WIDE - CH_DEPTH) * np.clip((r_in(x) - L.CH_RT) / 12, 0, 1)
def r_lo(x): return r_in(x) + HOTWALL + depth(x)                     # outside of the liner = inside of the jacket
XL = np.r_[6.0, 60, 100, np.arange(110, 176, 8), 175, 180, 185, 191, 197, 204, 212, 220, 228, X_JOINT]
def smooth_heat(xs, ts): return lambda v: np.interp(v[:, 0], xs, ts)

# ---------------------------------------------------------------- pressure shell: damping ring, liner, jacket, manifolds, skirt
def damping_ring():
    m = tube(49.5, 42, X_GK, 6, NC)
    return cut(m, ring(put(cyl(2.3, 35, 47.6, 12), aim((0, 0, 0), (0, 1, 0)) ) .translate((1.6, 0, 0)), 18, 0))
def chan_w(x): return np.clip((2 * np.pi * (r_in(x) + 1.6) / N_PITCH) * (.355 + .185 * np.clip((r_in(x) - L.CH_RT) / 8, 0, 1)), .6, 2.1)          # narrowest where the wall is hottest
def liner():
    xi = np.r_[6.0, XL[1:]]; m = rev(np.vstack([np.stack([xi, r_in(xi)], 1), np.stack([xi, r_lo(xi)], 1)[::-1]]), NC)
    xc = np.r_[X_CH0, XL[(XL > X_CH0 + 2) & (XL < X_CH1 - 2)], X_CH1]; w = chan_w(xc) / 2; a, b = np.interp(xc, XL, r_in(XL)) + HOTWALL, np.interp(xc, XL, r_lo(XL)) + 1
    c = skin(np.stack([np.stack([xc, r, s * w], 1) for r, s in ((a, -1), (b, -1), (b, 1), (a, 1))], 1))
    c = [rotx(c, 360 * k / N_PITCH) for k in range(N_PITCH) if k not in SKIP]
    taps = [move(put(cyl(.6, 38, 50, 12), aim((0, 0, 0), (0, 1, 0))), 60)]; tw = [put(cyl(1.0, 44.0, 50, 12), aim((60, 0, 0), (0, 1, 0)))]
    return cut(m, c, rotx(taps[0], A_SENS[0]), rotx(tw[0], A_SENS[1]))
A_SENS = [360 * s / N_PITCH for s in SKIP]
R_LAND = 53.2                                # collector and inlet manifold sit on lands of this radius: more than every hoop, so both slide on from the nozzle end
def jk_out():
    """Outside of the jacket: tube wall with hoops, closer together where the wall works hardest."""
    P = [(X_GK, 80), (X_GK + .8, 80), (X_GK + 9.2, 80), (-6, 79.2), (-6, 53), (-4.5, 52), (7, 52), (9.5, 49), (17.6, 49), (19, R_LAND), (27, R_LAND), (29, 50), (30.5, 49)]
    hoops = [40, 53, 67, 80, 93, 106, 118, 129, 139.5, 149.5, 159, 168, 176.5, 184.5, 192.5]
    f = lambda x: float(np.interp(x, XL, r_lo(XL))) + JK
    xs = []
    for h in hoops:
        wide = h in (53, 67); hh = 2.6 if h < 130 else 3.2
        P += [(h - 2.6, f(h - 2.6)), (h - 1.5, f(h) + hh), (h + 1.5, f(h) + hh), (h + 2.6, f(h + 2.6))]
    P += [(199.5, f(199.5)), (203, 51), (203.5, R_LAND), (208, R_LAND), (208.6, 47.6), (223.4, 47.6), (224, R_LAND), (228.4, R_LAND), (229.6, 50), (231.4, 53), (X_JOINT, 53)]
    return P
A_SPLIT = 38.0                               # the jacket is two halves, welded together round the finished lining
def jacket():
    """Two halves: the lining is wide at both ends and narrow in the middle, so a one-piece jacket could never slide on."""
    m = rev(np.vstack([[(X_GK, 49.5), (6, 49.5)], np.stack([XL, r_lo(XL)], 1), np.array(jk_out())[::-1]]), NC)
    f = lambda x: float(np.interp(x, XL, r_lo(XL)))
    # eight stiffeners bridge the narrow waist
    g = np.array([(112, 46.4), (118, 49.5), (140, 48.2), (165, 46.8), (196, 47), (206, 48), (206, 41), (195, f(195) + 1), (180, f(180) + 1), (160, f(160) + 1), (140, f(140) + 1), (120, f(120) + 1)])
    gs = Manifold.extrude(CrossSection([g if g_area(g) > 0 else g[::-1]]), 2.6).translate((0, 0, -1.3))
    gs = cut(gs, [put(cyl(r, -5, 5, 24), aim((x, y, 0), (0, 0, 1))) for x, y, r in ((154.3, 41.5, 2.8), (163.6, 40.0, 3.2), (172.3, 39, 3.4), (180.5, 38.6, 3.5), (188.6, 39, 3.2))])
    boss = lambda x, r, top: put(rev([(38, 0), (top, 0), (top, r - 1), (top - 1, r), (50.5, r), (47.5, r + 2.5), (38, r + 2.5)], 24), aim((x, 0, 0), (0, 1, 0)))
    m = U(m, [rotx(gs, 22.5 + 45 * k) for k in range(8)], [rotx(boss(60, 7.5, 53), a) for a in A_SENS], weld(48.3, 33.5, 2.2, .8, NC))
    core = rev(np.vstack([[(X_GK - 1, 0), (X_GK - 1, 49.5), (6, 49.5)], np.stack([XL, r_lo(XL)], 1), [(X_JOINT + 1, r_lo(X_JOINT)), (X_JOINT + 1, 0)]]), NC)
    win = lambda x0, x1, w: [rotx(box((x0, 40, -w / 2), (x1, 60, w / 2)), 360 * (2 * k + .5) / N_PITCH) for k in range(N_PITCH // 2)]
    h2 = [rotx(move(cyl(D_H2 / 2, X_GK - 1, -5, 16), 0, R_H2), 360 * k / N_H2) for k in range(N_H2)]; bh = [rotx(move(cyl(3.3, X_GK - 1, 0, 16), 0, L.CH_BC), 30 * k + 15) for k in range(12)]
    sc = [rotx(move(cyl(11, X_GK - .01, -4, 24), 0, 87.2), 30 * k) for k in range(12)]
    sens = [rotx(put(U(cyl(3.0, 47.4, 60, 16), cyl(1.9, 45.0, 48, 16)), aim((60, 0, 0), (0, 1, 0))), a) for a in A_SENS]
    m = biggest(cut(m, core, win(10, 17.5, 5.4), win(209, 222, 4.6), h2, bh, sc, sens))
    h = put(box((-60, 0, -120), (260, 120, 120)), rx(A_SPLIT)); return biggest(both(m, h)), biggest(cut(m, h))
def g_area(p): return .5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
def collector():
    """Closes the ring-shaped space where warm hydrogen leaves the channels and turns into the injector."""
    o = [(-6, 60), (-6, 62), (-1, 62), (1, 60.8), (10, 60.6), (15, 59.6), (20, 57.4), (23, 55.4), (26.8, 55), (26.8, R_LAND), (19.2, R_LAND), (17.5, 55.6), (12, 57.4), (8, 58), (-6, 58)]
    lug = put(rev([(57, 0), (67, 0), (67, 4), (66, 5), (62, 5.2), (57, 7)], 24), aim((6, 0, 0), (0, 1, 0)))
    m = U(rev(o, NC), [rotx(lug, a) for a in (60, 300)], [rotx(hull([box((-6, 59, -1.2), (-5, 62, 1.2)), box((2, 59, -1.2), (3, 62, 1.2)), box((18, 55, -1.2), (20, 57.3, 1.2))]), 7.5 + 15 * k) for k in range(24) if k not in (3, 4, 19, 20)])
    return cut(m, [rotx(put(cyl(1.6, 50, 70, 12), aim((6, 0, 0), (0, 1, 0))), a) for a in (60, 300)], rev([(-7, 0), (30, 0), (30, R_LAND), (-7, R_LAND)], NC))
A_CIN = 12.0
def cool_end(): b = loc(216, 53, A_CIN); d = et(A_CIN) * .97 + er(A_CIN) * .22 + np.array([.12, 0, 0]); d /= np.linalg.norm(d); return b, d
def cool_man():
    o = [(203.7, R_LAND), (203.7, 55), (205, 55.4), (209.5, 57.6), (213, 59), (219, 59), (222.5, 57.6), (227, 55.4), (228.3, 55), (228.3, R_LAND)]; i = [(208.2, 47), (208.2, R_LAND + .6), (211, 56.2), (213.5, 57), (218.5, 57), (221, 56.2), (223.8, R_LAND + .6), (223.8, 47)]
    b, d = cool_end(); p = [b, b + 12 * d, b + 27 * d]; s = sweep(p, [9.5, 8.5, 7.5], 0, 24); q = sweep([b - 3 * d, b + 12 * d, b + 28 * d], [7, 6.4, 5.5], 0, 24)
    e = aim(b + 27 * d, d); s = U(s, put(rev([(-5, 0), (0, 0), (0, FL_CO - .5), (-.5, FL_CO), (-3.4, FL_CO), (-5, 8)], 36), e))
    solid = rev(o[:1] + o[1:], NC); void = rev(i, NC); core = rev([(200, 0), (232, 0), (232, R_LAND), (200, R_LAND)], NC)
    lug = put(rev([(56, 0), (67, 0), (67, 4), (66, 5), (57, 6)], 24), aim((216, 0, 0), (0, 1, 0)))
    return biggest(cut(U(solid, s, [rotx(lug, a) for a in (60, 300)]), void, q, core, put(cyl(FL_CO + 1.5, 0, 12, 36), e), [rotx(put(cyl(1.6, 50, 70, 12), aim((216, 0, 0), (0, 1, 0))), a) for a in (60, 300)]))
def skirt():
    xs = np.r_[X_JOINT, np.arange(240, 288, 6.0), L.L_EXIT]; ri = r_in(xs); o = [(L.L_EXIT, L.CH_RE + 3.4), (287, L.CH_RE + 3.4), (285.5, float(r_in(285.5)) + SK)]
    for h in (274, 262, 251): o += [(h + 2.6, float(r_in(h + 2.6)) + SK), (h + 1.4, float(r_in(h)) + SK + 2.4), (h - 1.4, float(r_in(h)) + SK + 2.4), (h - 2.6, float(r_in(h - 2.6)) + SK)]
    o += [(242.5, float(r_in(242.5)) + SK), (240, 46), (239, 48), (238.4, 50), (236.6, 53), (X_JOINT, 53)]
    return rev(np.vstack([np.stack([xs, ri], 1), o]), NC)
def vband():
    """Half a clamp band. The second half is the same part turned by 180 degrees; each one carries a screw at one end and a threaded lug at the other."""
    fl = rev([(228, 48), (229.6, 50), (231.4, 53), (236.6, 53), (238.4, 50), (240, 48)], NC)
    b = rev([(230.2, 51), (231.4, 53), (236.6, 53), (237.8, 51), (239.6, 51.2), (239.4, 53), (237.4, 55.6), (230.6, 55.6), (229.4, 53.9), (229.2, 51.6)], NC)
    b = both(b, box((220, -80, 1), (245, 80, 80))); L1 = lambda y: hull([put(rod(4.6, -5.4, 5.4, .8, 24), aim((234, y * 60, 6.5), (1, 0, 0))), box((229.6, min(y * 54, y * 58), 1.5), (238.4, max(y * 54, y * 58), 12))])
    scr = put(U(cyl(2.0, -13, 11, 12), rev([(-12, 0), (-10, 0)] + [(-10, 2.0), (-12, 2.0)], 12), tube(4.2, 1.5, 10.5, 11.6, 24), cut(rev([(11.5, 0), (15.5, 0), (15.5, 3.1), (15, 3.6), (11.5, 3.6)], 24), prism(ngon(1.9, 6), 13.2, 16))), aim((234, 60, 0), (0, 0, 1)))
    hole = put(cyl(2.0, 0, 20, 12), aim((234, -60, 0), (0, 0, 1)) @ rx(180.0))
    m = cut(U(b, L1(1), L1(-1)), hole, put(cyl(2.4, 0, 30, 12), aim((234, -60, 0), (0, 0, 1))) if False else hole)
    return biggest(cut(U(m, scr), fl))

# ---------------------------------------------------------------- injector
X_PLT0, X_PLT1 = -62.0, -56.0                 # oxygen post plate
def horn(xc, a0, da, r0, ax, ar, wall=2.5, k=17, n=24, pw=1.6):
    """Crescent-shaped inlet volute wrapped round the injector: widest at the inlet, thinning to both tips. Returns (outside, inside)."""
    s = np.linspace(-1, 1, k); sc = 1 - .72 * np.abs(s) ** pw; q = np.arange(n) * 2 * np.pi / n; O, I = [], []
    for u, c in zip(s, sc):
        a = a0 + da * u; m = r0 + ar * c - 2.5; b = a0 + (da - 2.6) * u
        O.append([loc(xc + ax * (.35 + .65 * c) * np.cos(p), m + ar * c * np.sin(p), a) for p in q]); I.append([loc(xc + (ax * (.35 + .65 * c) - wall) * np.cos(p), m + max(ar * c - wall, .8) * np.sin(p), b) for p in q])
    return skin(np.array(O)), skin(np.array(I))
def fuel_path(): return np.array([loc(-56, 44, A_FUEL), loc(-63.3, 49.5, A_FUEL), loc(-70.6, 54.9, A_FUEL)])
X_AIR, R_AIR = -68.5, 57.0
def air_path(): return np.array([loc(X_AIR, 43, A_AIR), loc(X_AIR, 48, A_AIR), loc(X_AIR, R_AIR, A_AIR)])
def lox_path(): return np.array([loc(-76, 33, A_LOX), loc(-81.5, 45, A_LOX), loc(-86.5, 56, A_LOX)])
def end_frame(P): return aim(P[-1], P[-1] - P[-2])
def extend(P, a, b=0.0): u = P[0] - P[1]; v = P[-1] - P[-2]; return np.vstack([P[0] + u / np.linalg.norm(u) * a, P[1:-1], P[-1] + v / np.linalg.norm(v) * b])
FL_AIR, FL_LOX, FL_CO = AR_O + 2.6, LX_O + 2.4, 9.9          # weld lips of the branch joints: no screws, so each ring with its 12 branches goes on in one straight move
def screws(E, bc, nb, d, depth): return [put(cyl(d / 2, -depth, .5, 12), E @ rx(360 * (k + .5) / nb) @ shift(0, bc)) for k in range(nb)]
def body():
    n = 72
    shell = rev([(-62, 38), (-56, 38), (-56, R_CORE), (-7, R_CORE), (-7, 36), (0, 36), (0, R_COREO), (X_F1, R_COREO), (X_F1, 42), (X_F1, 80), (X_F1 - .8, 80), (X_F0 + .8, 80), (X_F0, 79.2), (X_F0, 64.5), (-29, 64.5), (-37, 63.5), (-41, 60), (-46, 52), (-50, 45.5), (-54, 42.5), (-62, 42.5)], NC)
    fo, fi = horn(-55, A_FUEL, 50, 40, 14, 10.5, pw=2.2); ao, ai = horn(-61, A_AIR, 74, 40, 17, 11, k=21, pw=1.8)
    hood = rev([(-60, 40), (-34, 40), (-34, 62), (-44, 61), (-52, 59), (-60, 54)], 96, 164, A_AIR - 82); wedge = [hull([rotx(rev([(-60, 40), (-34, 40), (-34, 62), (-44, 61), (-52, 59), (-60, 54)], 96, 1.5, 0), A_AIR + q * 81.5 - .75), rotx(box((-58, 40, -1), (-35, 43, 1)), A_AIR + q * 106)]) for q in (-1, 1)]
    fp, ap = fuel_path(), air_path(); EF, EA = end_frame(fp), end_frame(ap)
    stub = [sweep(fp, [15, 13.8, FU_O], 0, 36), sweep(ap, [25, 22.6, AR_O], 0, 48), put(U(rev([(-5, 0), (0, 0), (0, FL_AIR - .8), (-.8, FL_AIR), (-4, FL_AIR), (-5, FL_AIR - 1)], 48)), EA)]
    ribs = [rotx(hull([box((-30, 58, -1.4), (-29, 64.5, 1.4)), box((-52, 41, -1.2), (-51, 43, 1.2)), box((-44, 41, -1.2), (-40, 63.4, 1.2))]), a) for a in (57, 74, 92, 110, 243, 260, 277)]
    # flange stiffeners behind the seat stay inside the seat hole
    pads = [rotx(put(rev([(52, 0), (65, 0), (65, 5), (64, 6), (56, 7), (52, 9)], 24), aim((-34, 0, 0), (0, 1, 0))), a) for a in (83, 268)]
    plug = [rotx(put(prism(ngon(3.4, 6), 64.9, 65.9), aim((-34, 0, 0), (0, 1, 0))), a) for a in (83, 268)]
    m = U(shell, fo, ao, hood, wedge, stub, ribs, pads, plug)
    # voids. air ring space, open to the slot round the face, crossed by 12 webs that carry hydrogen
    cross = [U(put(cyl(4.3, 34, 60, 16), aim((-27, 0, 0), (0, 1, 0))), hull([move(cyl(4.3, -27, X_F1 + 2, 16), 0, R_H2), box((-27, 60, -4.3), (X_F1 + 2, 62, 4.3))])) for _ in (0,)]
    av = cut(rev([(-38, R_COREO), (-38, 55.5), (-35.5, 59.2), (-22.5, 59.2), (-20.5, 57), (-20.5, 46), (X_F1 - 1, 42), (X_F1 + .01, 42), (X_F1 + .01, R_COREO)], NC), [rotx(q, 360 * k / N_H2) for k in range(N_H2) for q in cross])
    aw = [rev([(-60, 40.5), (-37.5, 40.5), (-37.5, 55.5), (-46, 56), (-60, 51.5)], 96, 28.0, A_AIR - 80 + 32.4 * k) for k in range(5)]
    fw = [rotx(cbox((-53.5, 30, -4.5), (-40.5, 46, 4.5), 2), A_FUEL + d) for d in (-36, -18, 0, 18, 36)]
    corev = rev([(-63, 0), (1, 0), (1, 36), (-7, 36), (-7, R_CORE), (-56, R_CORE), (-56, 38), (-63, 38)], NC)
    h2 = [rotx(U(move(cyl(D_H2 / 2, -28.5, X_F1 + 1, 16), 0, R_H2), put(cyl(D_H2 / 2, 33, R_H2 + 1, 16), aim((-27, 0, 0), (0, 1, 0)))), 360 * k / N_H2) for k in range(N_H2)]
    bh = [rotx(move(cyl(3.3, X_F0 - 1, X_F1 + 1, 16), 0, L.CH_BC), 30 * k + 15) for k in range(12)]; sc = [rotx(move(cyl(11, X_F0 - .01, X_F1 + 1, 24), 0, 87.2), 30 * k) for k in range(12)]
    ap2 = extend(ap, 0, 2)
    bores = [sweep(extend(fp, 0, 2), [FU_B + .4, FU_B, FU_B], 0, 36), sweep(ap2, [AR_B, AR_B, AR_B], 0, 48)]
    # the inside of the air volute must not reach the fuel wall
    keep = cyl(45.3, -110, -59.5, NC); ai = cut(ai, cyl(41, -110, 0, NC), keep); bores[1] = cut(bores[1], cyl(40, -110, 0, NC), keep); fi = cut(fi, cyl(40, -110, 0, NC), keep); bores[0] = cut(bores[0], cyl(40, -110, 0, NC), keep)
    m = cut(m, cyl(43.2, -110, X_PLT0, NC)); m = cut(m, av, aw, ai, fi, fw, corev, bores, h2, bh, sc, put(cyl(FL_AIR + 1.5, 0, 14, 48), EA), rev([(X_F1, 36), (2, 36), (2, 60), (X_F1, 60)], NC) - cyl(R_COREO, -20, 3, NC))
    lands = [rotx(box((-14, R_COREO - .5, -1), (-1.5, 41.9, 1)), 360 * (k + .5) / N_SLOT) for k in range(N_SLOT)]            # ribs that split the air ring into slots
    m = U(m, lands); m = cut(m, corev)
    return biggest(m)
def dome():
    """Oxygen dome with its inlet and the igniter side tube cast through it."""
    n = NC; o = [(X_PLT0, 40.5), (X_PLT0, 42.5), (-64, 42.5), (-66, 40), (-78, 39.4), (-85, 37), (-91, 32), (-95, 24), (-97, 12), (-97, 0)]; i = [(X_PLT0, 0), (X_PLT0, 34), (-78, 34), (-84, 32), (-89, 27), (-92.5, 20), (-94, 10), (-94, 0)]
    P = lox_path(); E = end_frame(P); st = sweep(P, [12, 10.4, LX_O], 0, 36); fl = put(rev([(-6, 0), (0, 0), (0, FL_LOX - .5), (-.5, FL_LOX), (-4, FL_LOX), (-6, FL_LOX - 2.2)], 36), E)
    Ei = aim(loc(-76, 0, 0), er(A_IGN)); ig = put(U(cyl(7, 0, 40, 24), rev([(33, 0), (50, 0), (50, 11), (49, 12), (46, 12), (43, 9), (38, 9.5), (33, 13)], 36)), Ei); ax = cyl(7, -80, X_PLT0 - .0, 24)
    shell = cut(rev([(o[0][0], 0)] + o[1:], n), rev(i, n)); shell = U(shell, rev([(X_PLT0, 34), (X_PLT0, 42.5), (-64, 42.5), (-64, 34)], n))
    ribs = [cut(rotx(hull([box((-66, 20, -1.2), (-65, 42, 1.2)), box((-92, 12, -1.2), (-91, 33.4, 1.2)), box((-97.6, 6, -1.2), (-95, 22, 1.2))]), a), rev(i, n)) for a in (0, 45, 150, 195, 240, 285, 325)]
    boss = move(rev([(-101, 0), (-101, 7), (-100, 8), (-97, 8.6), (-92, 14), (-92, 0)], 24), 0); boss = cut(boss, rev(i, n))
    m = U(shell, st, fl, ribs, boss, both(U(ig, ax), U(rev(i, n), put(cyl(20, 30, 52, 24), Ei))))
    lb = sweep(extend(P, 6, 2), [LX_B + 1.5, LX_B + .5, LX_B], 0, 36)
    m = cut(m, cut(lb, U(ig, ax)), put(cyl(3.2, -1, 51, 20), Ei), put(cyl(5.0, 36, 51, 24), Ei), cyl(3.2, -78, -60, 20), cyl(IG_R, -70, -60, 36), [put(cyl(1.6, 40, 51, 12), Ei @ rx(90 * k + 45) @ shift(0, 8.6)) for k in range(4)], [])
    return m
def holes(r, x0, x1, n=12): c = cyl(r, x0, x1, n); return [rotx(move(c, 0, rr), t0 + 360 * k / m) for m, rr, t0 in ELEM for k in range(m)]
def post_plate():
    p = rev([(-62, 1.2), (-60, POST_B), (-1.5, POST_B), (-1.5, POST_R), (-56, POST_R), (-58, POST_R), (-58, 3.2), (-62, 3.2)], 12)
    P = [rotx(move(p, 0, rr), t0 + 360 * k / m) for m, rr, t0 in ELEM for k in range(m)]
    pl = cut(cyl(38, X_PLT0, X_PLT1, NC), holes(3.1, -63, -55), cyl(IG_R, -63, -55, 36)); return U(pl, P)
def distributor():
    m = cyl(R_CORE, -36, -34, NC); g = [rotx(move(cyl(1.3, -37, -33, 12), 0, r), t0 + 360 * k / n) for n, r, t0 in ((12, 16.2, 0), (18, 25.6, 0))for k in range(n)]
    return cut(m, holes(POST_R, -37, -33), cyl(IG_R, -37, -33, 36), g)
def face_plate():
    m = cut(U(cyl(36, -7, 0, NC), holes(SLV_O, -22, -6.5, 24)), holes(SLV_I, -23, 1, 24), cyl(IG_R, -8, 1, 36))
    return cut(m, rev([(-.8, 32.0), (1, 33.2), (1, 35.0), (-.8, 35.0)], NC)) if False else m
def ig_tube(): return cut(tube(IG_R, IG_B, -70, -1.0, 36), [])
def igniter():
    e = 50.0; b = rev([(e, 0), (e + 3, 0), (e + 4, 0), (e + 4, 11), (e + 3, 12), (e, 12)], 36)
    b = U(b, prism(ngon(8.4, 6), e + 4, e + 10), rev([(e + 10, 0), (e + 21, 0), (e + 21, 5), (e + 20, 6), (e + 17, 6), (e + 16.5, 5.2), (e + 15, 5.2), (e + 14.5, 6.4), (e + 11, 6.4), (e + 10, 7.4)], 24), rev([(e - 13, 0), (e, 0), (e, 5), (e - 12, 5), (e - 13, 4)], 24), cyl(1.3, 12, e - 12, 12), [put(bolt(3.2, 9, "cap", False), shift(e + 4) @ rx(90 * k + 45) @ shift(0, 8.6)) for k in range(4)])
    return put(b, aim(loc(-76, 0, 0), er(A_IGN)))
def gasket():
    m = tube(80, 42, X_F1, X_GK, NC); return cut(m, [rotx(move(cyl(3.3, -18, -15, 16), 0, L.CH_BC), 30 * k + 15) for k in range(12)], [rotx(move(cyl(D_H2 / 2, -18, -15, 16), 0, R_H2), 360 * k / N_H2) for k in range(N_H2)], [rotx(move(cyl(11, -18, -15, 24), 0, 87.2), 30 * k) for k in range(12)])
def sensor(kind):
    L_ = 26 if kind == "p" else 21; pin = [cyl(.99, 44.0, 47, 12)] if kind == "t" else []
    b = U(rev([(53, 0), (53, 6.2), (57, 6.2), (57, 0)], 24), cyl(3.0, 47.4, 53.5, 16), cyl(1.9, 46.2, 47.6, 16), prism(ngon(6.6, 6), 57, 62), rev([(62, 0), (55 + L_, 0), (55 + L_, 4.6), (54.4 + L_, 5.2), (68, 5.2), (67.4, 6), (65, 6), (64.4, 5), (62, 5)], 24) if kind == "p" else rev([(62, 0), (55 + L_, 0), (55 + L_, 3), (70, 3), (69, 4.4), (62, 4.4)], 24), pin)
    if kind == "p": b = cut(b, cyl(1.0, 40, 53, 12))
    return put(b, aim((60, 0, 0), (0, 1, 0)))
def sense_line():
    """Small tube along the chamber: links the two hydrogen manifolds so the cold end can be drained and compared."""
    a = np.array([(6, 67, 0), (6, 72, 0), (11, 76, 0), (24, 75, -2), (60, 60, -5), (110, 57, -3), (160, 57, 3), (200, 62, 4), (211, 72, 1.5), (216, 73, 0), (216, 67, 0)], float)
    a = np.vstack([[(6, 67, 0)], fillet([(6, 67, 0), (6, 75, 0), (40, 61, -5), (110, 55.5, -2), (180, 55.5, 3), (216, 77, 0), (216, 67, 0)], 13, 12)[1:]])
    nut_ = lambda x: put(U(prism(ngon(4.6, 6), 67, 71.5), rev([(71.5, 0), (73, 0), (73, 2.4), (71.5, 3.6)], 12)), aim((x, 0, 0), (0, 1, 0)))
    f = lambda x: float(np.interp(x, XL, r_lo(XL))) + JK + 2.6; feet = []           # two feet rest on hoops of the jacket
    for x in (67.0, 106.0):
        i = np.argmin(np.abs(a[:, 0] - x)); yy, zz = np.interp(x, a[2:-2, 0], a[2:-2, 1]), np.interp(x, a[2:-2, 0], a[2:-2, 2]); feet.append(cut(hull([box((x - 1.4, 48, zz - 5), (x + 1.4, 52.5, zz + 5)), put(cyl(3.4, -2.2, 2.2, 16), shift(x, yy, zz))]), rev([(x - 3, 0), (x + 3, 0), (x + 3, f(x)), (x - 3, f(x))], NC)))
    return cut(U(sweep(a, 2.2, 0, 12), feet, nut_(6), nut_(216)), sweep(extend(a, 1, 1), 1.0, 0, 12))
def sense_clip(x=118.0): return None

# ---------------------------------------------------------------- rings and branches (engine frame; branch k = branch 0 turned by 30 k)
KR = 96
def Lp(x, y, z): return (C0 @ np.array([x, y, z, 1.0]))[:3]
def Lv(d): return C0[:3, :3] @ np.asarray(d, float)
RG = {k: dict(R=v[0], x=v[1], r=v[2], w=v[3]) for k, v in L.RING.items()}
def ring_pt(name, dt): q = RG[name]; return pol(q["x"], q["R"], L.T_CH[0] + dt)
def ring_solid_of(name, dr=0.0): q = RG[name]; return torus(q["R"], q["r"] + dr, q["x"], 0, 36, KR)
def eng(P): return np.array([Lp(*p) for p in P])
def branch_paths():
    f = fuel_path(); df = f[-1] - f[-2]; df /= np.linalg.norm(df); a = air_path(); l = lox_path(); dl = l[-1] - l[-2]; dl /= np.linalg.norm(dl); cb, cd = cool_end(); ce = cb + 27 * cd
    q = lambda n, dt: (INV @ np.r_[ring_pt(n, dt), 1])[:3]
    def bez(p0, d0, l0, p1, back, l1, n=16):          # one smooth sweep: leaves p0 along d0, arrives at p1 out of the direction `back`
        b = np.asarray(back, float) / np.linalg.norm(back); t = np.linspace(0, 1, n)[:, None]; A_, B_ = p0 + np.asarray(d0) * l0, p1 + b * l1; return (1 - t) ** 3 * p0 + 3 * t * (1 - t) ** 2 * A_ + 3 * t ** 2 * (1 - t) * B_ + t ** 3 * p1
    F = bez(f[-1], df, 34, q("fuelgas", -11), (.62, .60, .50), 42)
    A = bez(a[-1], np.array([0, -1., 0]), 30, q("air", 6.5), (.05, .9, -.42), 34)
    X = bez(l[-1], dl, 24, q("lox", 8.0), (.80, -.12, .50), 50)
    c = bez(ce, cd, 26, q("coolant", 13), (-.45, -.35, -.82), 30)
    return dict(fuelgas=eng(F), air=eng(A), lox=eng(X), coolant=eng(c))
def taper(P, a, b): s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s /= s[-1]; e = np.clip(s * 1.15, 0, 1); return a + (b - a) * e * e * (3 - 2 * e), s
BR_R = dict(fuelgas=(FU_O, 17.0, 1.8), air=(AR_O, 23.5, 2.0), lox=(LX_O, 13.0, 2.0), coolant=(7.5, 9.0, 1.8))
def dense(P, step): s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], int(s[-1] / step) + 1); return np.stack([np.interp(t, s, P[:, i]) for i in range(3)], 1)
def start_frame(name): cb, cd = cool_end(); return C0 @ (end_frame(fuel_path()) if name == "fuelgas" else end_frame(air_path()) if name == "air" else end_frame(lox_path()) if name == "lox" else aim(cb + 27 * cd, cd))
def branch(name, P):
    ro, rr, w = BR_R[name]; n = 36 if name != "coolant" else 24; E = start_frame(name)
    if name in ("fuelgas",):                      # flexible convolutions take up the growth of the hot pipe
        P = np.vstack([P[:1], dense(P, 1.1)[1:]]); o, s = taper(P, ro, rr); t = s * np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))][-1]
        b = np.clip((t - 8) / 2, 0, 1) * np.clip((30 - t) / 2, 0, 1) * (1 - np.cos((t - 8) * 2 * np.pi / 4.4)) * 1.25; O, I = o + b, o - w + b * .92
    else: O, s = taper(P, ro, rr); I = O - w
    O = np.array(O); I = np.array(I); I[0] = ro - (FU_O - FU_B if name == "fuelgas" else AR_O - AR_B if name == "air" else LX_O - LX_B if name == "lox" else 2.0)
    PE = extend(P, 2.0); out = [sweep(PE, O, 0, n)]; bore = sweep(extend(P, 4.0), I, 0, n); cuts = [bore, ring_solid_of(name), put(cyl(60, -40, 0, 24), E)]
    fo = dict(air=FL_AIR, lox=FL_LOX, coolant=FL_CO, fuelgas=FU_O + 1.6)[name]      # weld neck with a rippled bead on the joint
    out.append(put(rev([(0, 0), (0, fo), (.6, fo + .8), (1.6, fo + 1.0), (2.6, fo + .7), (3.2, fo), (5, fo - .2), (7.5, ro + .1), (7.5, 0)], n), E))
    # weld bead where the branch meets the ring, following the saddle
    bead = both(sweep(P[-max(4, len(P) // 2):], O[-max(4, len(P) // 2):] + 1.4, 0, n), ring_solid_of(name, 1.3)); out.append(bead)
    m = cut(U(out), cuts); return biggest(m)
def branch_bore(name, P):
    ro, rr, w = BR_R[name]; O, s = taper(P, ro, rr); return both(sweep(P, O - w, 0, 24), ring_solid_of(name, 6))
def port_stub(name, ring_name):
    q = L.P[name]; E = L.port_frame(name); d = abs((RG[ring_name]["x"] - q["pos"][0]) if abs(q["dir"][0]) > .5 else np.hypot(*q["pos"][1:]) - RG[ring_name]["R"])
    o = put(U(rev([(-d, 0), (0, 0), (0, q["ro"]), (-3, q["ro"]), (-max(4, d - RG[ring_name]["r"]), q["ro"] + 1.2), (-d, q["ro"] + 1.6)], 48)), E); return o, put(cyl(q["ri"], -d, 1, 48), E)
def ring_part(name, ports, paths):
    q = RG[name]; add, sub = [torus(q["R"], q["r"], q["x"], 0, 36, KR)], [torus(q["R"], q["r"] - q["w"], q["x"], 0, 24, KR)]
    r = q["r"]; sleeve = rev([(-9, r - .5), (-7.6, r + 1.0), (-6, r + .4), (-5.6, r + 1.9), (5.6, r + 1.9), (6, r + .4), (7.6, r + 1.0), (9, r - .5)], 36)      # pipe joint: slip sleeve with a weld bead at each end
    land, tb, face = {"lox": (9.0, 15.0, 180), "air": (8.0, 13.0, 180), "fuelgas": (23.0, 14.0, 60), "coolant": (8.0, 20.0, 90)}[name]
    add += [put(sleeve, rx(30 * k + land) @ aim((q["x"], q["R"], 0), (0, 0, 1))) for k in range(12)]
    d = np.array([np.cos(face * D2R), np.sin(face * D2R), 0]); boss = put(U(rev([(r - 1.5, 0), (r + 4, 0), (r + 4, 5.4), (r + 3.4, 6), (r + 1.5, 6.4), (r - 1.5, 10)], 24), prism(ngon(4.6, 6), r + 4, r + 8), cyl(5.2, r + 3.5, r + 4.8, 24)), aim((q["x"], q["R"], 0), d))
    add += [rotx(boss, 30 * k + tb) for k in range(12)]                    # plugged measuring points
    for p in ports: o, i = port_stub(p, name); add.append(o); sub.append(i)
    b = branch_bore(name, paths[name]); sub += [rotx(b, 30 * k) for k in range(12)]
    return biggest(cut(U(add), sub, [torus(RG["lox"]["R"], RG["lox"]["r"] + .6, RG["lox"]["x"], 0, 36, KR)] if name == "fuelgas" else []))
def bracket():
    """Milled web at t=0: stands on the front of the thrust ring and carries the oxygen, air and hot gas rings in three open saddles."""
    O = np.array([(3240, 332), (3240, 424), (3232, 424), (3222, 436), (3205, 447), (3197, 442), (3190, 418), (3176, 386), (3163, 379), (3158, 383), (3152, 389), (3146, 386), (3146, 344), (3160, 336), (3176, 316), (3186, 292), (3196, 278), (3206, 268), (3214, 250), (3221, 238), (3229, 241), (3229.5, 296), (3223, 303), (3223, 326), (3233, 331)], float)
    cs = CrossSection([O if g_area(O) > 0 else O[::-1]]); web = Manifold.extrude(cs, 5.0).translate((0, 0, -2.5)); cap = Manifold.extrude(cs - cs.offset(-3.0, m3.JoinType.Miter), 11.0).translate((0, 0, -5.5))
    H = [put(cyl(r, -9, 9, 24), aim((x, y, 0), (0, 0, 1))) for x, y, r in ((3216, 408, 12), (3211, 376, 13), (3180, 357, 13), (3208, 342, 11), (3205, 312, 9), (3217, 432, 4.5))]
    foot = cbox((3234.5, 330, -15), (3240, 426, 15), 1); gus = [hull([box((3234, y - 1.5, -13), (3235, y + 1.5, 13)), box((3222, y - 1.5, -3), (3223, y + 1.5, 3))]) for y in (350, 392, 418)]
    m = cut(U(web, cap, foot, gus), H, [ring_solid_of(n) for n in ("lox", "air", "fuelgas")])
    return biggest(m)
def cool_clip(ringpart=None):
    """Saddle between the cold end of a chamber and the cooling ring (local frame)."""
    c = (INV @ np.r_[ring_pt("coolant", 0), 1])[:3]; r = RG["coolant"]["r"]
    arm = hull([cbox((210, 57, -10), (222, 61, 10), 1), box((221, 66, -7), (223, 68, 7))]); arm2 = hull([box((219, 63, -7), (222, 67, 7)), cbox((228, 80, -7), (233, 96, 7), 1)])
    m = cut(U(arm, arm2), put(ring_solid_of("coolant"), INV), rev([(200, 0), (232, 0), (232, R_LAND), (228.3, R_LAND), (228.3, 55), (227, 55.4), (222.5, 57.6), (219, 59), (213, 59), (209.5, 57.6), (205, 55.4), (200, 55)], NC))
    m = cut(m, put(cyl(4, -20, 20, 24), aim((219, 69, 0), (0, 0, 1)))) if False else m
    return biggest(m)

# ---------------------------------------------------------------- assembly
def heat_skirt(v): n = (v[:, 0] - X_JOINT) / (L.L_EXIT - X_JOINT); r = np.hypot(v[:, 1], v[:, 2]); inn = r < r_in(v[:, 0]) + .6; return np.where(inn, 880 + 40 * n, 545 + 300 * np.clip(n, 0, 1) ** .9)
def heat_jacket(v): return np.interp(v[:, 0], [-20, 30, 90, 140, 180, 205, 240], [330, 430, 540, 610, 640, 520, 400]) - 120 * (np.hypot(v[:, 1], v[:, 2]) > 55)
def heat_liner(v): r = np.hypot(v[:, 1], v[:, 2]); return np.where(r < r_in(v[:, 0]) + .6, np.interp(v[:, 0], [0, 100, 170, 185, 234], [500, 560, 640, 640, 560]), 330)
def heat_branch(P): return lambda v: np.interp(np.linalg.norm(v - P[0], axis=1), [0, 20, 60, 110], [500, 640, 700, 660])
def heat_fuelring(v): t = np.degrees(np.arctan2(v[:, 2], v[:, 1])) % 30; return 610 + 70 * np.exp(-((t - 4) / 5) ** 2) - 40 * np.exp(-((t - 22) / 3) ** 2)
def heat_air(v): t = np.degrees(np.arctan2(v[:, 2], v[:, 1])) % 30; return 575 + 25 * np.cos(np.radians(t * 12))
def build():
    P, paths = [], branch_paths(); X = lambda s, f="", h=None: Proto(s, heat=h, finish=f)
    JH = jacket()
    S = dict(body=X(body(), "cast"), dome=X(dome(), "cast"), posts=X(post_plate(), "machined"), dist=X(distributor(), "machined"), face=X(face_plate(), "machined"), igtube=X(ig_tube(), "machined"), ign=X(igniter(), "machined"), gasket=X(gasket(), "machined"),
             damp=X(damping_ring(), "machined"), liner=X(liner(), "machined", heat_liner), jacketA=X(JH[0], "brushed", heat_jacket), jacketB=X(JH[1], "brushed", heat_jacket), coll=X(collector(), "machined"), cman=X(cool_man(), "machined"), skirt=X(skirt(), "lathe", heat_skirt), band=X(vband(), "polished"),
             psen=X(sensor("p"), "machined"), tsen=X(sensor("t"), "machined"), line=X(sense_line(), "polished"), clip=X(cool_clip(), "machined"), bolt=X(put(bolt(L.D_CHB, 32), shift(-6)), "machined"), brk=X(bracket(), "machined"))
    nm = lambda s, k: f"{s}, chamber {k + 1}"
    for k in range(L.N_CH):
        F = L.chamber_frame(k); c = lambda s: f"chambers_{s}_{k + 1:02d}"; ax = lambda d, o=0.0: tuple(F[:3, 0] * d + er(L.T_CH[k]) * o)
        def add(i, name, fn, mat, pr, ex, t, M=F, notes=""): P.append(Part(c(i), nm(name, k), G, fn, mat, S[pr], M, ex, [c(q) for q in t], notes=notes))
        add("body", "Injector body", "Leads fuel gas, warm hydrogen and air to the chamber in separate passages.", NI, "body", ax(-60, 60), ["gasket"])
        add("dome", "Oxygen dome", "Spreads the oxygen evenly over all the injector tubes.", NI, "dome", ax(-170, 60), ["body", "posts"])
        add("posts", "Oxygen tube plate", f"Sends oxygen through {N_ELEM} fine tubes straight to the injector face.", N625, "posts", ax(-125, 60), ["body"])
        add("dist", "Gas spreader plate", "Evens out the fuel gas and holds the oxygen tubes steady.", SS, "dist", ax(-20, 60), ["body", "posts"])
        add("face", "Injector face plate", "Wraps every jet of oxygen in a sleeve of fuel as it enters the chamber.", CU, "face", ax(20, 60), ["body"])
        add("igtube", "Igniter guide tube", "Carries the starting flame through the middle of the injector.", N625, "igtube", ax(-95, 60), ["posts", "dome"])
        add("igniter", "Igniter", "Makes the spark that lights the chamber.", "Aluminium 6061 (anodised)" if False else TI, "ign", tuple(np.array(ax(-170, 60)) + F[:3, :3] @ er(A_IGN) * 60), ["dome"])
        add("gasket", "Head seal", "Keeps hot gas from leaking between the injector and the chamber.", BR, "gasket", ax(45, 60), ["body", "jacketA", "jacketB"])
        add("damper", "Sound damping ring", "Swallows pressure waves near the injector with a row of small tuned holes.", CU, "damp", ax(75, 60), ["gasket", "jacketA", "liner"])
        add("liner", "Copper chamber lining", f"Holds the fire while hydrogen flows through {N_CHAN} narrow channels in its wall.", CU, "liner", ax(150, 60), ["jacketA", "jacketB"])
        [add(f"jacket{q}", f"Chamber jacket half {q}", "Closes the cooling channels and takes the pressure of the chamber.", NI, "jacket" + q, tuple(np.array(ax(110, 130)) + F[:3, :3] @ er(A_SPLIT + 0) * (70 if q == "A" else -70)), ["liner"]) for q in "AB"]
        add("collector", "Warm hydrogen collector", "Gathers hydrogen from the cooling channels and passes it to the injector.", NI, "coll", ax(110, 190), ["jacketA", "jacketB"])
        add("coldring", "Cooling inlet manifold", "Shares the cooling hydrogen between all the channels in the wall.", CU, "cman", ax(200, 170), ["jacketA", "jacketB"])
        add("skirt", "Chamber nozzle", "Speeds up the exhaust before it reaches the central plug.", N625, "skirt", ax(330, 60), ["jacketA", "liner", "bandA"])
        [add(f"band{q}", f"Nozzle clamp half {q}", "Clamps the nozzle to the cooled chamber.", SS, "band", tuple(np.array(ax(260, 60)) + F[:3, 2] * (50 if q == "A" else -50)), ["jacketA", "jacketB", "skirt"], M=F @ rx(90 + (0 if q == "B" else 180))) for q in "AB"]
        add("psensor", "Chamber pressure sensor", "Measures the pressure inside the chamber.", SS, "psen", tuple(np.array(ax(110, 130)) + F[:3, :3] @ er(A_SENS[0]) * 50), ["jacketA"], M=F @ rx(A_SENS[0]))
        add("tsensor", "Wall temperature sensor", "Measures how hot the copper wall is.", BR, "tsen", tuple(np.array(ax(110, 130)) + F[:3, :3] @ er(A_SENS[1]) * 50), ["jacketB"], M=F @ rx(A_SENS[1]))
        add("line", "Pressure balance tube", "Links both ends of the cooling jacket so that their pressures can be compared.", SS, "line", tuple(np.array(ax(110, 190)) + F[:3, :3] @ er(60 if k % 2 else 300) * 40), ["collector", "coldring"], M=F @ rx(60 if k % 2 else 300))
        P.append(Part(c("coolclip"), nm("Cooling ring bracket", k), G, "Holds the cooling ring to the cold end of the chamber.", TI, S["clip"], F, ax(200, 220), [c("coldring"), "chambers_ring_coolant"]))
        for j in range(L.N_CHB): P.append(Part(f"{c('bolt')}_{j + 1:02d}", f"Chamber bolt {j + 1}, chamber {k + 1}", G, "Clamps the chamber and its injector to the thrust ring.", A286, S["bolt"], F @ rx(30 * j + 15) @ shift(0, L.CH_BC), ax(180, 60), [c("jacketA" if (30 * j + 15 - A_SPLIT + 90) % 360 < 180 else "jacketB")]))
    info = dict(lox=("Oxygen ring", "Shares the oxygen between the 12 chambers.", SS, "polished", "Oxygen", (-330, 0)), air=("Air ring", "Shares the compressed air between the 12 chambers.", NI, "brushed", "Air", (-200, 0)),
                fuelgas=("Fuel gas ring", "Shares the hydrogen-rich gas between the 12 chambers.", N625, "brushed", "Fuel gas", (-250, 0)), coolant=("Cooling ring", "Feeds the 12 chamber walls with hydrogen that is far cooler than the flame.", SS, "polished", "Cooling", (200, 0)))
    ports = dict(lox=["LOX_RING_IN"], air=[f"AIR_IN_{i}" for i in range(6)], fuelgas=["FUEL_RING_IN"], coolant=["COOL_RING_IN"]); end = dict(lox="dome", air="body", fuelgas="body", coolant="coldring")
    for n, (nme, fn, mat, fin, word, ex) in info.items():
        P.append(Part(f"chambers_ring_{n}", nme, G, fn, mat, X(ring_part(n, ports[n], paths), fin, heat_fuelring if n == "fuelgas" else heat_air if n == "air" else None), None, (ex[0], 0, 0)))
        b = X(branch(n, paths[n]), fin, heat_branch(paths[n][0]*1.0) if n == "fuelgas" else heat_air if n == "air" else None)
        for k in range(12): P.append(Part(f"chambers_branch_{n}_{k + 1:02d}", f"{word} branch {k + 1}", G, {"lox": "Brings oxygen from the ring to one chamber.", "air": "Brings compressed air from the ring to one chamber.", "fuelgas": "Brings fuel gas to one chamber and flexes as the metal grows hot.", "coolant": "Brings cooling hydrogen from the ring to one chamber wall."}[n], mat, b, rx(30 * k), tuple(np.array([ex[0] * .8, 0, 0]) + er(15 + 30 * k) * (40 if n != "air" else -20)), [f"chambers_ring_{n}", f"chambers_{end[n]}_{k + 1:02d}"]))
    for k in range(12): P.append(Part(f"chambers_bracket_{k + 1:02d}", f"Ring bracket {k + 1}", G, "Carries the oxygen, air and fuel gas rings on the thrust ring.", TI, S["brk"], rx(30 * k), (-120, 0, 0), [f"chambers_ring_{n}" for n in ("lox", "air", "fuelgas")] + ["thrust_ring"]))
    return P

# ---------------------------------------------------------------- the reasons, for visitors; sizes are read from the variables above
def why():
    W = {}; B = "chamber"; R0 = L.CH_RI
    def w(k, match, purpose, fits, design, rejected, material, dims, cond, order, frm, seats, bench=""):
        W[k] = dict(match=match, purpose=purpose, how_it_fits=fits, why_this_design=design, rejected=[dict(option=a, why_not=b) for a, b in rejected], material_why=material, dimensions=dims, conditions_wanted=cond, assembly=dict(order=order, arrives_from=frm, seats_on=seats, bench=bench))
    n = r"_\d\d$"; r1 = lambda x: round(float(x), 2)
    w("liner", "^chambers_liner" + n, "Holds the burning gas and passes its heat to hydrogen that is far cooler than the flame.", "Sits inside the two jacket halves, with the damping ring in front and the nozzle behind. Without it the jacket would face the fire and melt.",
      "The copper left between fire and hydrogen is very thin, and the channels get narrower and shallower at the throat, where the heat is greatest, so that the hydrogen runs faster there.",
      [("Fewer, wider channels under a thicker wall", "Our first version had 62 channels under 1.5 mm of copper; the calculation gave a throat much hotter than the alloy can stand."), ("A bare metal wall without cooling", "No metal we list survives this gas for long at the throat.")],
      "This copper alloy moves heat far better than nickel or steel and keeps useful strength when warm.", dict(wall_mm=HOTWALL, count=N_CHAN, channel_depth_at_throat_mm=CH_DEPTH, channel_width_at_throat_mm=r1(chan_w(L.L_THROAT)), bore_mm=2 * R0, throat_bore_mm=2 * L.CH_RT), ["temperature", "pressure"], 1, "bench", [], B)
    w("jacket", "^chambers_jacket[AB]" + n, "Closes the cooling channels and carries the pressure of the chamber.", "Two halves are welded together round the lining and share the front flange. Without them the channels would be open and the thin copper would burst.",
      "The lining is wide at both ends and narrow in the middle, so the jacket has to come in halves. Hoops sit closer together near the throat, and eight ribs keep the narrow waist from bending.",
      [("A one-piece jacket", "It could not slide over the wide ends of the lining."), ("Smooth thick walls", "Hoops give the same stiffness with less metal.")], "Nickel alloy stays strong when warm and can be welded.", dict(wall_mm=JK, count=2, flange_radius_mm=L.CH_FL, hydrogen_holes=N_H2), ["pressure", "load"], 2, "local radial", ["liner"], B)
    w("damper", "^chambers_damper" + n, "Swallows pressure waves near the injector.", "Lies between the head seal and the lining, inside the front of the jacket. Without it a pressure wave could grow until it damages the chamber.", "Eighteen small blind holes face the chamber; gas moving in and out of them takes energy from a wave.",
      [("Ribs standing on the injector face", "They sit in the hottest gas and need cooling of their own.")], "Copper spreads the heat quickly, so no spot gets too hot.", dict(count=18, hole_bore_mm=4.6, bore_mm=2 * R0), ["temperature", "pressure"], 3, "local -x", ["liner", "jacket"], B)
    w("collector", "^chambers_collector" + n, "Gathers warm hydrogen from the wall channels.", f"Welded over a ring of slots in the jacket. Without it the hydrogen would escape instead of turning into the {N_H2} holes that lead to the injector.", "A curved ring with small ribs needs little metal for its pressure. Its bore is larger than every hoop, so it slides on from the nozzle end.",
      [("Copper", "The calculated stress was above what copper can carry; nickel alloy is stronger."), ("Pipes outside the flange", "They would need eleven more joints per chamber.")], "Changed from copper to nickel alloy after the stress was calculated.", dict(wall_mm=2.8, slots=N_PITCH // 2, land_radius_mm=R_LAND), ["pressure", "temperature"], 4, "local +x", ["jacket"], B)
    w("coldring", "^chambers_coldring" + n, "Shares cooling hydrogen between all the wall channels.", "Covers a groove in the jacket near the nozzle and is fed by one branch of the cooling ring. Without it only a few channels would get hydrogen.", "The inlet enters at a slant so that the hydrogen swirls round the whole groove. It slides on from the nozzle end like the collector.",
      [("Feeding the channels at the injector end", "The coolest hydrogen would then reach the throat last, after it had warmed up.")], "Copper alloy spreads heat evenly and joins well to the pipes.", dict(wall_mm=2.0, bore_mm=11.0, slots=N_PITCH // 2), ["pressure", "temperature"], 5, "local +x", ["jacket"], B)
    w("body", "^chambers_body" + n, "Keeps fuel gas, hydrogen and air apart until they reach the chamber.", "Its flange is squeezed between the chamber and the thrust ring, and all other injector parts sit inside it. Without it the gases would meet too early.",
      f"Fuel gas and air each arrive in a crescent that thins out as gas leaves it. {N_H2} hydrogen tubes cross the air space inside the casting, so no hydrogen pipe is needed outside. Air enters the chamber through {N_SLOT} slots round the edge.",
      [("A web across the air space at every hydrogen hole", "Our first version had them; a section picture showed that they shut most of the air slots off."), ("A small air inlet", "The first inlet was too narrow for the air flow in the calculation, so it was made wider.")], "Nickel alloy can be cast in this shape and carries both hot gas and cooling hydrogen.",
      dict(air_bore_mm=2 * AR_B, fuel_bore_mm=2 * FU_B, hydrogen_tubes=N_H2, hydrogen_bore_mm=D_H2, air_slots=N_SLOT, count=12), ["pressure", "temperature", "load"], 10, "local -x", ["gasket"], B)
    w("dist", "^chambers_dist" + n, "Spreads the fuel gas evenly and steadies the oxygen tubes.", "Fits across the fuel space inside the injector body, and every oxygen tube passes through it. Without it the long tubes would shake.", "Small holes between the tubes make the gas share itself out.", [("No plate, only the space", "The gas enters from one side, so the near tubes would get more than the far ones.")], "Stainless steel is easy to drill and stands the warm gas.", dict(thickness_mm=2.0, gas_holes=30, tube_holes=N_ELEM), ["temperature", "pressure"], 11, "local -x", ["body"], B)
    w("posts", "^chambers_posts" + n, "Carries oxygen through the fuel space to the injector face.", "The plate closes the front of the fuel space and is held down by the oxygen dome. Without it oxygen and fuel would mix inside the injector.", f"{N_ELEM} fine tubes give {N_ELEM} thin jets, which mix and burn faster than a few thick ones.", [("19 larger tubes", "Thicker jets need a longer chamber to burn completely.")], "This nickel alloy resists both oxygen and hot gas.", dict(count=N_ELEM, bore_mm=2 * POST_B, wall_mm=r1(POST_R - POST_B)), ["pressure", "speed"], 12, "local -x", ["body", "dist"], B)
    w("igtube", "^chambers_igtube" + n, "Leads the starting flame through the middle of the injector.", "Runs from the oxygen dome through the tube plate to the face. Without it the flame would start inside the injector.", "The middle place in the pattern of tubes is left free for it, so the flame starts at the centre of all the jets.", [("An igniter through the chamber wall", "It would have to cross the cooling channels.")], "The nickel alloy stands short bursts of flame.", dict(bore_mm=2 * IG_B, wall_mm=r1(IG_R - IG_B)), ["temperature"], 13, "local -x", ["posts"], B)
    w("dome", "^chambers_dome" + n, "Spreads oxygen over all the tubes.", "Welded to the front of the injector body, where it presses the tube plate down. Without it the oxygen would have no way into the tubes.", "The rounded cap carries pressure with a thin wall. The igniter passes through it in its own cast tube, sealed from the oxygen.", [("A flat bolted cover", "It would be thicker, and its bolts would not pass through the hole in the thrust ring.")], "Nickel alloy is hard to set alight in oxygen compared with steel or titanium.", dict(bore_mm=2 * LX_B, wall_mm=5.0), ["pressure", "temperature"], 14, "local -x", ["body", "posts"], B)
    w("face", "^chambers_face" + n, "Wraps every oxygen jet in a sleeve of fuel.", "Pressed into the rear of the injector body. Without it the fuel would enter as one ring instead of many small sleeves.", "Each oxygen tube ends a little inside its own fuel sleeve, so mixing starts before the gas leaves.", [("Jets that hit each other", "They also mix well, but they push hot gas back against the face.")], "Copper spreads heat into the fuel that flows behind it.", dict(count=N_ELEM, sleeve_bore_mm=2 * SLV_I, thickness_mm=7.0), ["temperature", "pressure"], 15, "local +x", ["body"], B)
    w("gasket", "^chambers_gasket" + n, "Seals the joint between injector and chamber.", "Squeezed between two flanges by the twelve chamber bolts. Without it gas would leak out of the joint.", "One plate seals the chamber, the hydrogen holes and the bolt holes together.", [("Separate seal rings", f"There would be {N_H2 + 1} loose rings to keep in place.")], "Bronze is soft enough to follow both faces and carries heat away.", dict(thickness_mm=X_GK - X_F1, bore_mm=2 * R0, holes=N_H2 + L.N_CHB), ["pressure", "temperature"], 9, "local -x", ["jacket"], B)
    w("igniter", "^chambers_igniter" + n, "Makes the spark that starts the fire.", "Screwed to the side of the oxygen dome. Without it the chamber could not be started.", "It sits at the side, because the big rings leave no room in front of the dome.", [("One igniter in front, on the centre line", "The oxygen and fuel gas rings are in the way.")], "Titanium is light and this end stays cool.", dict(screws=4), ["temperature"], 16, "local radial", ["dome"], B)
    w("psensor", "^chambers_psensor" + n, "Tells the engine computer the pressure in the chamber.", "Screwed into a boss on the jacket, over a fine hole through the lining. Without it nobody would know whether a chamber burns well.", "One cooling channel is left out at this place, so the hole does not cut into one.", [("Measuring in the fuel pipe", "It shows a problem in the chamber too late.")], "Stainless steel does not rust and seals well.", dict(tap_bore_mm=1.2), ["pressure"], 6, "local radial", ["jacket"], B)
    w("tsensor", "^chambers_tsensor" + n, "Shows how hot the copper wall is.", "Its tip rests in a small pocket in the lining. Without it a blocked channel would go unnoticed.", "The tip stops short of the hot surface, in a place where one channel is left out.", [("Measuring only the hydrogen outlet", "It gives an average and hides one hot spot.")], "Bronze carries heat well to the sensor tip.", dict(tip_diameter_mm=2.0), ["temperature"], 7, "local radial", ["jacket"], B)
    w("line", "^chambers_line" + n, "Lets the pressures at both ends of the cooling jacket be compared.", "Runs from the collector to the inlet manifold along the jacket. Without it a slow blockage would be hard to notice.", "It bends gently past the hoops, so it can stretch when the jacket gets warm.", [("Two separate gauges", "Twice as many cables and sensors for one answer.")], "Stainless steel tube bends easily and does not rust.", dict(outside_diameter_mm=4.4, bore_mm=2.0), ["pressure"], 8, "local radial", ["collector", "coldring"], B)
    w("bolt", r"^chambers_bolt_\d\d_\d\d$", "Holds a chamber against the thrust ring.", "Goes from the rear through both flanges into the thrust ring. Without the twelve bolts the chamber pressure would open the joint.", "They go in from the rear, where a long tool has room between the chambers.", [("Bolts from the front", "The injector pipes would block the tool.")], "This steel keeps its grip when it gets warm.", dict(diameter_mm=L.D_CHB, count=L.N_CHB, circle_radius_mm=L.CH_BC), ["load"], 21, "local +x", ["jacket"])
    w("skirt", "^chambers_skirt" + n, "Speeds the gas up before it reaches the plug.", "Clamped behind the cooled chamber. Without it much of the push of the hot gas would be lost.", "It is short, because the central plug does the rest of the work. Three hoops keep the thin wall round.", [("A long bell", "It would be heavy, and the plug already guides the gas."), ("Cooling channels to the very end", "More hydrogen and weight; the gas is less fierce here.")], "This nickel alloy stands high heat without cooling; its colours in our picture come from a heat estimate.", dict(wall_mm=SK, throat_bore_mm=2 * L.CH_RT, exit_bore_mm=2 * L.CH_RE), ["temperature", "pressure"], 30, "local +x", ["jacket", "liner"])
    w("band", "^chambers_band[AB]" + n, "Clamps the nozzle to the chamber.", "Two halves grip the slanted edges of both flanges. Without them the nozzle would be blown off.", "Two screws replace a ring of bolts, so the nozzle can be changed quickly.", [("A ring of small bolts", "The bolt heads would leave less room between the chamber and the plug.")], "Stainless steel is tough and stands the warmth.", dict(count=2, screws=2), ["load", "temperature"], 31, "local radial", ["skirt", "jacket"])
    w("coolclip", "^chambers_coolclip" + n, "Holds the cooling ring in place.", "Joins the cooling ring to the inlet manifold of each chamber. Without it the ring would hang on its thin branches.", "A slim arm with a curved seat fits the ring closely.", [("Clamps on the outer frame", "No frame passes near the ring.")], "Titanium is light and lets little heat through.", dict(count=12), ["load"], 26, "local -x", ["coldring"])
    w("bracket", r"^chambers_bracket" + n, "Carries three heavy rings.", "Stands on the front of the thrust ring between two chambers. Without it the injectors would have to carry the rings.", "The curved seats are open to the front, so each ring is simply laid in. Large windows save weight.", [("Closed clamps round each ring", "The rings could then not be laid in one after another.")], "Titanium gives stiffness with little weight.", dict(thickness_mm=5.0, count=12), ["load"], 20, [-1, 0, 0], ["thrust_ring"])
    T = dict(lox=("oxygen", "Oxygen", SS, "Stainless steel is safe with cold oxygen and polishes well."), air=("compressed air", "Air", NI, "The compressed air is hot, so titanium, our first choice, would weaken; nickel alloy does not."), fuelgas=("hydrogen-rich gas", "Fuel gas", N625, "Nickel alloy keeps its strength in hot gas."), coolant=("cooling hydrogen", "Cooling hydrogen", SS, "Stainless steel copes with hydrogen and keeps its strength at this moderate heat."))
    for i, (k, (what, nm_, m_, mw)) in enumerate(dict(air=T["air"], fuelgas=T["fuelgas"], lox=T["lox"], coolant=T["coolant"]).items()):
        q = RG[k]; frm = [1, 0, 0] if k == "coolant" else [-1, 0, 0]; ro, rr, wa = BR_R[k]; bn = nm_.lower() + " ring with branches"
        w("ring_" + k, f"^chambers_ring_{k}$", f"Shares {what} between the twelve chambers.", "Its twelve branches are welded on first; then the whole ring is laid in place. Without it every chamber would need its own long pipe.", "A full circle feeds each branch from two sides, so all chambers get nearly the same flow.", [("Twelve separate pipes", "They would not fit between the struts and the bypass ducts.")], mw, dict(wall_mm=q["w"], outside_radius_mm=q["r"], ring_radius_mm=q["R"], count=1), ["pressure", "temperature"], (22 + i) if k != "coolant" else 25, frm, ["bracket"] if k != "coolant" else ["coldring"], bn)
        w("branch_" + k, f"^chambers_branch_{k}" + n, f"Leads {what} from the ring into one chamber.", "Welded to the ring at one end and to the chamber at the other. Without it that chamber would stay without " + what + ".",
          "It leaves the ring at a slant and widens at its root, so the flow turns gently." + (" Its folds bend when the pipe gets hot and grows." if k == "fuelgas" else ""), [("A straight pipe with a sharp T joint", "The flow would tear off the wall and the joint would crack sooner."), ("Small bolted flanges", "Their screws point another way than the ring moves in, so the ring could not be fitted in one go.")], mw,
          dict(wall_mm=wa, bore_mm=2 * dict(fuelgas=FU_B, air=AR_B, lox=LX_B, coolant=5.5)[k], root_radius_mm=rr, count=12), ["pressure", "temperature", "speed"], (22 + i) if k != "coolant" else 25, frm, [], bn)
    return W
if __name__ == "__main__":
    import json, os, sys
    from common import ROOT
    os.makedirs(f"{ROOT}/src/why", exist_ok=True); json.dump(why(), open(f"{ROOT}/src/why/chambers.json", "w"), indent=1); print(len(why()), "families written")
