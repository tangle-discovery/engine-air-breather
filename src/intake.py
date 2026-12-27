"""Inlet: sliding shock-cone spike, fixed hub, six hollow struts and a double-skinned cowl. Owner: intake engineer. mm, engine axes (see common.py)."""
import numpy as np
from cad import *
from common import Part
import layout as L

G = "Inlet"; N = 96; LITE = False; GAP = 0.03                       # GAP: assembly clearance between seated faces (counts as contact, never overlaps)
IN718, IN625, TI, SS, A286 = "Nickel alloy (Inconel 718)", "Nickel alloy (Inconel 625)", "Titanium 6Al-4V", "Stainless steel 321", "Steel A286 (fasteners)"
CMC, NB, BRG, AL, ALB, BRZ, GRA, CAB, CU, SIN, GLA = "Ceramic composite (C/SiC)", "Niobium alloy C-103", "Bearing steel 440C", "Aluminium-lithium 2195", "Aluminium 6061 (anodised)", "Bronze", "Graphite", "Cable (silicone jacket)", "Copper alloy (GRCop-42)", "Silicon nitride", "Glass-fibre sleeve"
T_STR = [30 + 60 * k for k in range(6)]                # strut angles; panel joints sit at 60*k
TAN = np.tan(L.CONE_HALF * D2R)
def _n(r, n): n = n or seg(r); return n if not LITE else min(n, 60) if r > 60 else max(6 if r < 9 else 12, n // 2)
_cyl, _tube, _sweep, _rev = cyl, tube, sweep, rev
def rev(p, n=None, deg=360.0, t0=0.0):
    m = max(q[1] for q in p); return _rev(p, n if not LITE or deg < 360 else min(n or seg(m), 60 if m > 120 else 36 if m > 45 else 24), deg, t0)
def cyl(r, x0, x1, n=None, r1=None): return _cyl(r, x0, x1, _n(r, n), r1)
def tube(ro, ri, x0, x1, n=None): return _tube(ro, ri, x0, x1, _n(ro, n))
def sweep(P, ro, ri=0.0, n=None, closed=False): return _sweep(P, ro, ri, max(6, (n or 12) // 2) if LITE else n, closed)
# ---------- flow contours, all sampled on fixed grids so that every part follows exactly the same facets
X_SH, R_SH = 1330.0, 345.0; X_TH = 1285.0; X_OUT1 = 1650.0
def herm(x, x0, r0, m0, x1, r1, m1):
    h = x1 - x0; s = (np.asarray(x, float) - x0) / h; return (2*s**3 - 3*s**2 + 1) * r0 + (s**3 - 2*s**2 + s) * h * m0 + (3*s**2 - 2*s**3) * r1 + (s**3 - s**2) * h * m1
gH = np.unique(np.r_[np.linspace(0, L.X_LIP, 34), np.linspace(L.X_LIP, X_SH, 13), np.linspace(X_SH, L.XA, 17)])
rH = np.where(gH <= L.X_LIP, gH * TAN, np.where(gH <= X_SH, herm(gH, L.X_LIP, L.X_LIP * TAN, TAN, X_SH, R_SH, 0), herm(gH, X_SH, R_SH, 0, L.XA, L.RA_IN, .12))); rH[1:-1] += .006 * (-1.0) ** np.arange(len(gH) - 2)   # the tiny ripple keeps rings alive for the heat colour
XLIP_ = [1104., 1112., 1121., 1131., 1143., 1156., 1169.]        # extra rings so the heat colour of the lip is smooth
gC = np.unique(np.r_[XLIP_, 1192., 1206., 1223., 1245., 1265., np.linspace(L.X_LIP, X_TH, 5), np.linspace(X_TH, L.XA, 19)]); rC = np.where(gC <= X_TH, L.R_LIP, herm(gC, X_TH, L.R_LIP, 0, L.XA, L.RA_OUT, .12))
gO = np.unique(np.r_[XLIP_, 1192., 1205., np.linspace(L.X_LIP, X_OUT1, 18)]); rO = herm(gO, L.X_LIP, L.R_LIP + .25, .165, X_OUT1, 571.0, .13); rO[1:-1] += .006 * (-1.0) ** np.arange(len(gO) - 2)
HUB, COWL, OUT = (gH, rH), (gC, rC), (gO, rO)
def R(c, x): return np.interp(x, *c)
def xs(c, x0, x1): g = c[0]; return np.r_[x0, g[(g > x0 + 1e-6) & (g < x1 - 1e-6)], x1]
def line(c, x0, x1, d=0.0, few=False): x = np.r_[x0, x1] if few else xs(c, x0, x1); return [(a, b + d) for a, b in zip(x, R(c, x))]
def lineJ(c, x0, x1, a=True, b=True, w=1.0): return ([(x0, R(c, x0) - w)] if a else []) + line(c, x0 + w * a, x1 - w * b) + ([(x1, R(c, x1) - w)] if b else [])   # edges broken at the expansion joints so that the joint reads as a crisp line
def shell(top, bot, n=None, **k): return rev(top + bot[::-1], n or N, **k)              # both lists run front to back
def solidof(c, x0, x1, d=0.0): return shell(line(c, x0, x1, d), [(x0, 0), (x1, 0)])
def flow_area(x): return np.pi * (R(COWL, x) ** 2 - R(HUB, x) ** 2) * 1e-6        # m2, struts not subtracted
def sector(p, w0, w1): return rev(p, N, w1 - w0, w0)                             # w0, w1 multiples of 3.75 keep the facets in phase
def wedge(t0, t1, x0, x1, r0, r1): a = np.linspace(t0, t1, max(2, int((t1 - t0) / 8) + 2)) * D2R; k = 1 / np.cos((a[1] - a[0]) / 2); p = np.stack([np.cos(a), np.sin(a)], 1); return prism(np.vstack([p * r1 * k, p[::-1] * r0]), x0, x1)
def normal(c, x, t): s = (R(c, x + 2) - R(c, x - 2)) / 4; return aim(pol(x, R(c, x), t), er(t) - np.array([s, 0, 0]), (1, 0, 0) if s < 5 else None)
def screws(c, pts, r=2.7, dep=.35):
    """Cutters that leave flush countersunk screw heads (recess and socket) at the (x, angle) points of a contour."""
    q = cyl(r, -dep, 3, 6) if LITE else U(cyl(r, -dep, 3, 8), prism(ngon(1.35, 4), -1.5, 1)); return [put(q, normal(c, x, t)) for x, t in pts]
def rowt(n, t0=0.0): return [t0 + 360.0 * k / n for k in range(n)]
def grid(c, x0, x1, nt, skin, depth, rib=3.0, skip=None):
    """Triangular pockets on the inside of a shell of revolution."""
    rm = R(c, .5 * (x0 + x1)); w = 2 * np.pi * rm / nt; k = max(1, int(round((x1 - x0) / (w * .866)))); h = (x1 - x0) / k; q = 1 - 1.9 * rib / h; C = []
    for i in range(k):
        for j in range(2 * nt):
            t = (j + (i % 2)) * 180.0 / nt; s = 1 if j % 2 else -1; xc = x0 + h * (i + (.36 if j % 2 else .64))
            if skip and skip(xc, t): continue
            P = []
            for dx, dt in ((s * h * .64 * q, 0), (-s * h * .36 * q, .5 * q), (-s * h * .36 * q, -.5 * q)):
                r = R(c, xc + dx); P += [pol(xc + dx, r - skin, t + dt * 360 / nt), pol(xc + dx, r - depth - 6, t + dt * 360 / nt)]
            C.append(hull(np.array(P)))
    return C
def ribdrum(c, x0, x1, depth, nt):
    """Cutter that planes the rib tops to a coarse polygon (keeps the lands exact and the pockets cheap)."""
    n = 2 * nt; x = np.linspace(x0, x1, 2 if x1 < 1070 else 5); return rev([(x0, 0), (x1, 0)] + [(a, (R(c, a) - depth - .1) / np.cos(np.pi / n)) for a in x[::-1]], n)
def tilt(x): return np.interp(x, [0, 120, 330, 480, 760, 1060, 1345, 1700], [1180, 1050, 900, 800, 690, 560, 460, 420])      # shown temperature along the spike (illustrative)
heatx = lambda v: tilt(v[:, 0])
heatlip = lambda v: np.interp(v[:, 0], [1097, 1112, 1135, 1165, 1200], [1050, 900, 790, 680, 560])
heatcowl = lambda v: np.interp(v[:, 0], [1180, 1215, 1270, 1340, 1700], [600, 560, 520, 470, 400])
def heads(x, bc, n, d, t0=0.0, flip=False, lo=None): b = bolt(d, .5, "hex"); return [put(b, M) for M in bolts_at(x, bc, n, t0, flip)]

# ---------- main dimensions
J = [230.0, 470.0, 760.0, 1060.0]; SLIT = 0.8; LAND = 16.0; DEP = 8.0            # expansion joints of the spike skin
R_CT, R_CTI = 55.0, 46.0; X_CT0, X_CT1 = 630.0, 1650.0                            # fixed centre tube
R_SL, R_SLI, X_SL0, X_SL1 = 341.0, 337.5, 1326.0, 1478.0; TRAVEL = 90.0          # sliding sleeve behind the shoulder
R_CL, T_CL = 92.0, 90.0                                                          # tip coolant line: radius and angle of its long straight
X_NOSE, X_HS = 1345.8, 1400.0; X_H1 = 1510.0; X_H2 = 1636.0
X_ROD, X_BP, X_CON = 1497.0, 1540.0, 1579.0; R_BP, R_CON = 9.0, 5.0             # in each strut: tie bolt, bleed pipe, service tube
SK = 2.4                                                                         # cowl skin thickness
XF1, XF2, XF3, XF4 = (1180.4, 1202.0), (1288.0, 1306.0), (1432.0, 1450.0), (1592.0, 1610.0)
R_ACT, X_HORN = 470.0, 1372.0

def spike(A):
    # ----- tip
    x1 = J[0] - .4; cav = [(58, 0)] + [(x, r - 6.2) for x, r in line(HUB, 62, 172)] + [(172, 40), (x1, 40)]
    tip = rev(lineJ(HUB, 0, x1, False) + [(x1, 40)] + cav[::-1][1:-1] + [(58, 0)], 96)
    A("intake_spike_tip", "Spike tip", "Meets the oncoming air first and starts the shock wave that slows it down.", CMC, Proto(tip, heat=heatx, finish="machined"), ex=(-900, 0, 0), to=["intake_tip_holder"])
    ho = shell([(192, 39.97), (J[0] - .4, 39.97), (J[0] - .4, R(HUB, J[0]) - 1.2), (J[0] + .4, R(HUB, J[0]) - 1.2), (J[0] + .4, R(HUB, J[0] + .4) - 4.03), (246, R(HUB, J[0] + .4) - 4.03)], [(192, 30), (218, 24), (219, 15), (226, 15), (226, 8.03), (238, 8.03), (238, 50), (246, 52)], 48)
    ho = cut(U(ho, tube(15, 8.03, 236, 254, 36)), ring(put(cyl(4, 215, 245, 12), shift(0, 33)), 12))
    A("intake_tip_holder", "Tip holder", "Screws into the hollow tip and joins it to the metal cone behind.", NB, Proto(ho, finish="machined"), ex=(-760, 0, 0), to=["intake_spike_cone_1"])
    jet = cut(U(tube(7.97, 5, 226, 250, 24), rev([(110, 3), (226, 5), (226, 7.97), (222, 7), (122, 5.5), (110, 4)], 24), tube(11, 5, 219, 226, 24)), [put(cyl(1.1, -9, 9, 8), aim((118 + 14 * i, 0, 0), er(60 * k))) for i in range(3) for k in range(3)])
    A("intake_tip_cooling_jet", "Tip cooling jet", "Sprays cold helium onto the inside of the hot tip.", CU, Proto(jet, finish="machined"), ex=(-830, 0, 0), to=["intake_tip_holder"])
    # ----- three cone segments
    names = ["front", "middle", "rear"]; mats = [NB, IN625, IN625]; nt = [14, 16, 18]
    for i in range(3):
        a, b = J[i] + .4, J[i + 1] - .4; d0 = 4 if i == 0 else DEP; r0 = R(HUB, a) - d0; s = shell(lineJ(HUB, a, b), [(a, r0), (a + LAND, r0)] + line(HUB, a + LAND + 2, b, -DEP, True))
        s = cut(s, ribdrum(HUB, a + LAND + 3, b - LAND - 3, DEP - .5, nt[i]))
        s = cut(s, grid(HUB, a + LAND + 5, b - LAND - 5, nt[i], 2.6, DEP, [2.2, 3.8, 5.0][i]), screws(HUB, [(b - 8, t) for t in rowt([8, 12, 18][i])] + [(a + 8, t) for t in rowt([8, 12, 18][i], 7.5)], [2.2, 2.7, 2.7][i]))
        A(f"intake_spike_cone_{i+1}", f"Spike cone, {names[i]} section", "Part of the smooth cone that squeezes the air before it enters the engine.", mats[i], Proto(s, heat=heatx, finish="machined"), ex=(-680 + 150 * i, 0, 0), to=[f"intake_spike_frame_{i+1}"])
    # shoulder segment
    a, b = J[3] + .4, 1345.0; r0 = R(HUB, a) - DEP; bore = R_SL + GAP
    lo = [(a, r0), (a + LAND, r0)] + line(HUB, a + LAND + 2, 1286, -DEP) + [(1289, R(HUB, 1289) - 3.5), (1322, bore), (b, bore)]
    s = shell(lineJ(HUB, a, b, True, False), lo); C = []
    for q in range(2):
        for k in range(48): t = 7.5 * k + 3.75 * q; C.append(put(box((-9, -1.8, -8), (9, 1.8, 8)), aim(pol(1299 + 12 * q, 341, t), er(t) + np.array([-.5, 0, 0]), (1, 0, 0)) @ rx(90)))
    s = cut(s, ribdrum(HUB, a + LAND + 3, 1248, DEP - .5, 20)); s = cut(s, grid(HUB, a + LAND + 5, 1244, 20, 2.6, DEP, 5.0), C, screws(HUB, [(a + 8, t) for t in rowt(24)] + [(1335, t) for t in rowt(24)]))
    A("intake_spike_shoulder", "Spike shoulder", "The widest part of the spike; it makes the narrowest gap for the air and sucks away the slow layer through its slots.", IN625, Proto(s, heat=heatx, finish="machined"), ex=(-230, 0, 0), to=["intake_spike_frame_3", "intake_spike_aft_bulkhead"])
    # ----- frames under the joints
    def rim(x, w=3.6):
        ra, rb = R(HUB, x) - DEP - GAP, R(HUB, x + .4) - DEP - GAP; return shell(line(HUB, x - LAND, x - .4, -DEP - 2 * GAP, True) + [(x - .4, ra + 5.5), (x + .4, ra + 5.5), (x + .4, rb), (x + LAND, rb)], [(x - LAND, R(HUB, x - LAND) - DEP - 3.6), (x - 3, R(HUB, x - 3) - DEP - 3.8), (x + 3, rb - w), (x + LAND, rb - w)])
    # frame 1 (x=470): cone that takes the pull of the drive tube
    x = J[1]; rr = R(HUB, x) - 11; f = U(rim(x), rev([(x - 2, rr + .5), (x + 2, rr + .5), (x + 3, 100), (x + 26, 44), (x + 50, 38), (x + 50, 22.03), (x - 14, 22.03), (x - 14, 34), (x + 8, 40), (x - 2, 98)], N // 2), put(cyl(12, x - 8, x + 14, 24), rx(T_CL) @ shift(0, R_CL)))
    f = cut(f, put(cyl(7.08, x - 40, x + 60, 24), rx(T_CL) @ shift(0, R_CL)), ring(put(cyl(11, x - 30, x + 40, 16), shift(0, 75)), 9, 110, ()))
    A("intake_spike_frame_1", "Spike pull frame", "Passes the push and pull of the drive into the cone.", IN625, Proto(f, finish="machined"), ex=(-600, 0, 0), to=["intake_spike_cone_2", "intake_push_tube"])
    x = J[2]; rr = R(HUB, x) - 11; f = U(rim(x), rev([(x - 2.2, rr + .5), (x + 2.2, rr + .5), (x + 2.2, 82), (x + 6, 74), (x + 37, 72), (x + 37, 62.03), (x - 26, 62.03), (x - 26, 72), (x - 6, 74), (x - 2.2, 82)], N // 2))
    f = U(cut(f, ring(put(cyl(23, x - 20, x + 20, 20), shift(0, 142)), 12, 0), put(cyl(11, x - 8, x + 8, 24), rx(T_CL) @ shift(0, R_CL))), [rotx(box((x - 14, 66, -1.5), (x + 15, rr - 4, 1.5)), 15 + 30 * k) for k in range(12)])
    A("intake_spike_frame_2", "Spike front bearing frame", "Holds the front slide bearing and keeps the cone round.", IN625, Proto(f, finish="machined"), ex=(-450, 0, 0), to=["intake_spike_cone_3", "intake_front_bush"])
    x = J[3]; rr = R(HUB, x) - 11; f = U(rim(x), rev([(x - 2, rr + .5), (x + 2, rr + .5), (x + 2, 224), (x + 12, 224), (x + 12, 219), (x - 12, 219), (x - 12, 224), (x - 2, 224)], N)); f = cut(f, ring(put(cyl(14, x - 9, x + 9, 12), shift(0, 246)), 24))
    A("intake_spike_frame_3", "Spike ring frame", "Stiffens the wide end of the cone so it keeps its exact shape.", IN625, Proto(f, finish="machined"), ex=(-300, 0, 0), to=["intake_spike_cone_3", "intake_spike_shoulder"])
    f = shell(line(HUB, 1252, 1284, -DEP - GAP), [(1252, R(HUB, 1252) - 12), (1264, R(HUB, 1264) - 13), (1290, 82), (1262, 74), (1262, 62.03), (1330, 62.03), (1330, 72), (1300, 76), (1297, 84), (1271, R(HUB, 1271) - 13), (1284, R(HUB, 1284) - 12)])
    rb = hull(np.array([(1262, 74, -1.5), (1262, 74, 1.5), (1291, 74, -1.5), (1291, 74, 1.5), (1268, 326, -1.5), (1268, 326, 1.5), (1258, 326, -1.5), (1258, 326, 1.5)], float))
    lug = rotx(rev([(1284, 0), (1312, 0), (1312, 11), (1278, 15), (1278, 0)], 24).translate((0, 200, 0)), 195)
    f = U(f, [rotx(rb, 30 * k + 15) for k in range(12)], lug, put(cyl(15, 1280, 1304, 24), rx(T_CL) @ shift(0, R_CL))); f = cut(f, put(cyl(9.4, 1240, 1320, 24), rx(T_CL) @ shift(0, R_CL)), rotx(cyl(3, 1290, 1320, 12).translate((0, 200, 0)), 195))
    A("intake_spike_aft_bulkhead", "Spike rear bulkhead", "Closes the back of the cone and carries the rear slide bearing.", IN625, Proto(f, finish="machined"), ex=(-140, 0, 0), to=["intake_spike_shoulder", "intake_rear_bush"])
    s = cut(rev([(X_SL0, R_SLI), (X_SL1 - 8, R_SLI), (X_SL1 - 8, R_SLI - 5), (X_SL1, R_SLI - 5), (X_SL1, R_SL), (X_SL0, R_SL)], N), ring(put(cyl(9, 325, 350, 12), aim((1408, 0, 0), (0, 1, 0))), 24))
    A("intake_spike_sleeve", "Spike sliding sleeve", "Slides inside the fixed hub so no gap opens when the spike moves.", IN625, Proto(s, finish="polished"), ex=(-60, 0, 0), to=["intake_spike_shoulder"])
    # ----- slide bearings
    def bush(x0, x1): b = tube(62.0, R_CT + .05, x0, x1 - 4, 48); return cut(U(b, tube(70, R_CT + .05, x1 - 4, x1, 48)), ring(box((x0 - 1, R_CT - 1, -3), (x1 + 1, R_CT + 1.6, 3)), 12, 15))
    A("intake_front_bush", "Front slide bearing", "Lets the spike glide along the fixed centre tube.", SIN, Proto(bush(738, 801), finish="machined"), ex=(-450, 0, 160), to=["intake_spike_frame_2", "intake_centre_tube"])
    A("intake_rear_bush", "Rear slide bearing", "Guides the wide end of the spike on the centre tube.", SIN, Proto(bush(1266, 1334), finish="machined"), ex=(-140, 0, 160), to=["intake_spike_aft_bulkhead", "intake_centre_tube"])
    # ----- fixed centre tube and drive
    ct = U(tube(R_CT, R_CTI, X_CT0, X_CT1, 48), rev([(1641, R_CT - 1), (X_CT1, R_CT - 1), (X_CT1, 78), (1641, 78)], 48)); ct = cut(ct, cyl(R_CTI, X_CT0 - 1, X_CT1 + 1, 48), ring(put(cyl(3.3, 1630, 1660, 12), shift(0, 68)), 12), ring(put(cyl(7, 30, 60, 24), aim((860, 0, 0), (0, 1, 0))), 6), ring(put(cyl(7, 30, 60, 24), aim((1010, 0, 0), (0, 1, 0))), 6, 30))
    A("intake_centre_tube", "Spike centre tube", "Fixed rail that carries the whole sliding spike.", IN625, Proto(ct, finish="polished"), ex=(150, 0, 0), to=["intake_hub_rear_bulkhead", "intake_hub_front_bulkhead"])
    g = rev([(622, 30.05), (668, 30.05), (668, R_CTI - GAP), (X_CT0, R_CTI - GAP), (X_CT0, 53), (624, 53), (622, 50)], 48); A("intake_drive_gland", "Drive tube guide", "Keeps the drive tube central and wipes it clean.", SIN, Proto(g, finish="machined"), ex=(-520, 0, 160), to=["intake_centre_tube", "intake_push_tube"])
    pt = rev([(444, 17), (1195, 25), (1203, 25), (1203, 41), (1196, 41), (1192, 30), (520, 30), (520, 22), (444, 22)], 48); pt = cut(U(cut(pt, cyl(25, 530, 1210, 48)), tube(30, 25, 529, 1192, 48)), ring(put(cyl(2.7, 1190, 1210, 10), shift(0, 35.5)), 8))
    A("intake_push_tube", "Spike drive tube", "Pushes and pulls the spike along the centre tube.", IN718, Proto(pt, finish="polished"), ex=(-380, 0, -220), to=["intake_ball_nut", "intake_spike_frame_1"])
    x = J[1] - 14; nt_ = cut(U(prism(ngon(33, 6), x - 14, x - 1.5), tube(34, 22.03, x - 1.5, x, 36)), cyl(22.03, x - 20, x + 5, 48)); A("intake_drive_locknut", "Drive tube lock nut", "Clamps the drive tube to the spike.", IN718, Proto(nt_, finish="machined"), ex=(-660, 0, 120), to=["intake_spike_frame_1", "intake_push_tube"])
    nu = rev([(1203, 14.05), (1275, 14.05), (1275, 22), (1271, 24), (1216, 24), (1212, 41), (1203, 41)], 48); nu = cut(nu, [rev([(1222 + 9 * i, 14), (1227 + 9 * i, 14), (1226 + 9 * i, 17), (1223 + 9 * i, 17)], 48) for i in range(5)], ring(put(cyl(2.7, 1190, 1220, 10), shift(0, 35.5)), 8)); tb = sweep(smooth([(1222, 22, 5), (1226, 26.5, 6), (1240, 27.5, 0), (1256, 26.5, -6), (1260, 22, -5)], 5), 2.6, 0, 10)
    A("intake_ball_nut", "Drive nut", "Turns the spin of the screw into a straight push.", BRG, Proto(U(nu, tb), finish="machined"), ex=(-160, 0, -220), to=["intake_push_tube", "intake_drive_screw"])
    X0, X1, pit = 1090.0, 1552.0, 24.0; x = np.arange(X0, X1 + .1, pit / 6); th = np.arange(12) * 2 * np.pi / 12; ph = (x[:, None] / pit - th[None] / (2 * np.pi)) % 1.0; ph = np.minimum(ph, 1 - ph); env = np.clip(np.minimum(x - X0 - 6, X1 - x - 10) / 6, 0, 1)[:, None]
    rad = 14 - 2.8 * env * np.clip((.26 - ph) / .14, 0, 1); sc = skin(np.stack([np.broadcast_to(x[:, None], rad.shape), rad * np.cos(th), rad * np.sin(th)], 2)); sc = U(sc, rev([(X1 - 3, 0), (1640, 0), (1640, 9), (1638, 10), (1592, 10), (1592, 12), (1562, 12), (1562, 16.5), (X1 - 3, 16.5)], 48)); sc = cut(sc, cyl(5, X0 - 5, 1630, 16), rev([(1629, 0), (1633, 0), (1629, 5)], 16))
    A("intake_drive_screw", "Spike drive screw", "Turns in its bearings to move the spike forwards or back.", BRG, Proto(sc, finish="machined"), ex=(60, 0, -220), to=["intake_screw_bearing_inner_1", "intake_ball_nut"])
    hs = rev([(1554, 30), (1560, 30), (1560, 34.03), (1592, 34.03), (1592, R_CTI - GAP), (1554, R_CTI - GAP)], 48); A("intake_screw_housing", "Screw bearing housing", "Holds the screw bearings inside the centre tube.", IN718, Proto(hs, finish="machined"), ex=(230, 0, -220), to=["intake_centre_tube", "intake_screw_bearing_outer_1"])
    inn = rev([(0, 12.03), (14, 12.03), (14, 20), (9.5, 20), (4.5, 17), (0, 17)], 48); ou = rev([(0, 26.6), (4.5, 26.6), (9.5, 29.5), (14, 29.5), (14, 34), (0, 34)], 48)
    bl = U(cut(tube(24.4, 22.1, 2.8, 10.8, 48)), [sphere(4.6, 8 if LITE else 12, tuple(pol(6.8, 23.2, 30 * k))) for k in range(12)]); bl = cut(bl, rev([(-1, 0), (15, 0), (15, 20.06), (9.5, 20.06), (4.5, 17.06), (-1, 17.06)], 48), rev([(-1, 26.5), (4.5, 26.5), (9.5, 29.4), (15, 29.4), (15, 40), (-1, 40)], 48)); pi_, po, pb = Proto(inn, finish="polished"), Proto(ou, finish="polished"), Proto(bl)
    for k in range(2):
        M = shift(1562.0 + 14 * k + .0); e = (290 + 60 * k, 0, -220)
        A(f"intake_screw_bearing_inner_{k+1}", f"Screw bearing {k+1}, inner ring", "Grips the drive screw and runs on the balls.", BRG, pi_, M, ex=e, to=["intake_drive_screw"]); A(f"intake_screw_bearing_balls_{k+1}", f"Screw bearing {k+1}, balls and cage", "Rolls between the rings so the screw turns freely.", "Silicon nitride", pb, M, ex=(e[0] + 20, 0, -220), to=[f"intake_screw_bearing_inner_{k+1}"])
        A(f"intake_screw_bearing_outer_{k+1}", f"Screw bearing {k+1}, outer ring", "Sits still and passes the load to the housing.", BRG, po, M, ex=(e[0] + 40, 0, -220), to=["intake_screw_housing"])
    ret = rev([(1590.0, 27), (1592.0, 27), (1592, 30), (1595, 30), (1595, R_CTI - GAP), (1592, R_CTI - GAP), (1592, 33.9), (1590, 33.9)], 48); A("intake_screw_bearing_clamp", "Screw bearing clamp", "Holds the bearings in their housing.", IN718, Proto(ret, finish="machined"), ex=(420, 0, -220), to=["intake_screw_housing", "intake_screw_bearing_outer_2"])
    ro = cut(rev([(1599, 10.03), (1634, 10.03), (1634, 25), (1599, 25)], 48), ring(put(box((1598, -1, -1), (1635, 3, 1)), shift(0, 23)), 12)); A("intake_motor_rotor", "Spike motor rotor", "Spins the drive screw when the motor is powered.", GRA, Proto(ro, finish="machined"), ex=(480, 0, -220), to=["intake_drive_screw"])
    st = cut(tube(R_CTI - GAP, 25.6, 1597, 1636, 48), ring(put(hull([box((1596, 28, -1.6), (1637, 29, 1.6)), box((1596, 38, -3), (1637, 39, 3))]), eye()), 18), ring(box((1596, 25, -.9), (1637, 30, .9)), 18)); A("intake_motor_stator", "Spike motor stator", "Its magnetic field turns the rotor inside it.", CU, Proto(st, finish="machined"), ex=(540, 0, -220), to=["intake_centre_tube"])
    cap = U(rev([(X_CT1, 0), (X_CT1 + 4, 0), (X_CT1 + 7, 60), (X_CT1 + 7, 77), (X_CT1, 77)], 72), [put(bolt(6, .5, "hex", False), M) for M in bolts_at(X_CT1 + 7, 68, 12)], rev([(X_CT1 + 2, 0), (1684, 0), (1684, 11), (1680, 13), (1664, 13), (1662, 17), (X_CT1 + 2, 17)], 36).translate((0, 30, 0)), tube(45.9, 40, 1641, X_CT1 + 1, 48)); A("intake_motor_cover", "Spike motor cover", "Closes the motor and carries its electrical plug.", TI, Proto(cap, finish="machined"), ex=(640, 0, -220), to=["intake_centre_tube"])
    # ----- position sensor
    M = rx(195) @ shift(0, 200); sb = cut(U(tube(9, 4.4, 1404, 1496, 24), cyl(9, 1496, 1500, 24), cyl(16, 1503, 1507.97, 24), cyl(9, 1499, 1504, 24), tube(10.5, 4.4, 1404, 1410, 24)), cyl(4.4, 1400, 1494, 24)); A("intake_position_sensor", "Spike position sensor", "Measures exactly how far the spike has moved.", IN625, Proto(sb, finish="machined"), M, ex=(60, *(er(195) * 260)[1:]), to=["intake_hub_front_bulkhead"])
    sr = U(rod(4, 1312, 1455, .8, 24), cyl(2.95, 1294, 1313, 12), cyl(9, 1312, 1319, 6)); A("intake_position_rod", "Position sensor rod", "Moves with the spike inside the sensor.", IN718, Proto(sr, finish="polished"), M, ex=(-60, *(er(195) * 260)[1:]), to=["intake_spike_aft_bulkhead"])
    # ----- tip coolant line
    p = [(1000, 0, R_CL), (700, 0, R_CL), (480, 0, R_CL), (440, 0, R_CL), (345, 0, 40), (290, 0, 2), (270, 0, 0), (250, 0, 0)]; P1 = np.vstack([[p[0]], [p[1]], smooth([(500, 0, R_CL), (470, 0, R_CL), (440, 0, R_CL), (415, 0, 88), (378, 0, 60), (340, 0, 24), (310, 0, 4), (290, 0, 0), (268, 0, 0), (250, 0, 0)], 11)]); ts = U(sweep(P1, 7.0, 5.0, 24), cut(put(rod(12, 0, 12, 1, 6), shift(258)), cyl(6.5, 250, 280, 24)))
    A("intake_coolant_slide_tube", "Tip coolant sliding tube", "Carries cold helium forward to the tip as the spike moves.", IN625, Proto(ts), ex=(-560, 0, 260), to=["intake_spike_frame_1", "intake_tip_cooling_jet"])
    tf = put(U(tube(9, 7.35, 832, 1556, 24), tube(15, 7.35, 1548, 1556, 6)), shift(0, 0, R_CL)); A("intake_coolant_fixed_tube", "Tip coolant fixed tube", "Feeds helium into the sliding tube.", IN625, Proto(tf), ex=(80, 0, 260), to=["intake_hub_front_bulkhead", "intake_coolant_clip"])
    cl = U(tube(61, R_CT + GAP, 1040, 1054, N), cbox((1040, -14, 57), (1054, 14, 106), 1.5)); cl = cut(cl, cyl(R_CT + GAP, 1030, 1060, N), put(cyl(9.03, 1030, 1060, 24), shift(0, 0, R_CL))); A("intake_coolant_clip", "Coolant tube clip", "Holds the coolant tube to the centre tube.", IN718, Proto(cl, finish="machined"), ex=(-20, 0, 230), to=["intake_centre_tube", "intake_coolant_fixed_tube"])

# ---------- struts: local frame of each strut is +Y outwards; section in (x, z)
def strut_sec(y, inner=0.0):
    u = (y - 345) / 130; le = 1428 + 30 * u; c = 212 - 40 * u; th = .172; n = 15; e = 0.0
    if not inner: d = np.interp(y, [330, R(HUB, 1500) - 2, R(HUB, 1500) + 4, R(HUB, 1500) + 12, 452, 462, 474, 540], [6, 6, 2.6, 0, 0, 2.0, 5, 5]); q = airfoil(c + 2 * d, th * c / (c + 2 * d) + 1.4 * d / c, 0, n); return q + [le - d, 0]
    f = .5 * (1 - np.cos(np.linspace(0, np.pi, 400))); yt = 5 * th * c * (.2969 * np.sqrt(f) - .126 * f - .3516 * f**2 + .2843 * f**3 - .1036 * f**4) - inner; ok = f[yt > 1.2]; g = np.linspace(ok[0], ok[-1], n); h = np.interp(g, f, yt); X = le + c * g
    return np.vstack([np.stack([X, h], 1), np.stack([X, -h], 1)[::-1]])
def strut_solid(ys, inner=0.0): return skin([np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], 1) for y in ys for q in [strut_sec(y, inner)]])
def ydrill(r, x, y0, y1, n=24, z=0): return put(cyl(r, y0, y1, n), aim((x, 0, z), (0, 1, 0)))
HUBFOOT = lambda x, t: abs((t - 30 + 30) % 60 - 30) < 7.5

def hub(A):
    r9 = R_SL + .6; a = X_NOSE
    s = shell(line(HUB, a, X_HS), [(a, r9), (1364, r9), (1364, 344.0), (X_HS, 344.0)]); s = cut(s, screws(HUB, [(1391, t) for t in rowt(24)]))
    A("intake_hub_nose_ring", "Hub nose ring", "Fixed ring that the sliding spike tucks into.", NB, Proto(s, heat=heatx, finish="machined"), ex=(60, 0, 0), to=["intake_hub_skin", "intake_seal_retainer"])
    A("intake_spike_seal", "Spike sliding seal", "Stops air leaking past the sliding sleeve.", SIN, Proto(rev([(1364, R_SL + GAP), (1373, R_SL + GAP), (1373, 344.0 - GAP), (1364, 344.0 - GAP)], N), finish="polished"), ex=(100, 0, 0), to=["intake_spike_sleeve", "intake_seal_retainer"])
    A("intake_seal_retainer", "Seal retaining ring", "Traps the sliding seal and bridges the hub joint.", NB, Proto(rev([(1373, r9), (1424, r9), (1424, 344 - GAP), (1373, 344 - GAP)], N), finish="machined"), ex=(140, 0, 0), to=["intake_hub_nose_ring", "intake_hub_skin"])
    # hub skin
    x1 = L.XA; lo = [(X_HS, 344.0), (1424, 344.0)] + line(HUB, 1428, 1626, -DEP) + [(1628, 377), (X_H2, 377), (X_H2, 396), (1642, R(HUB, 1642) - 4)] + line(HUB, 1644, 1686, -4) + [(1690, L.RA_IN_FL), (x1, L.RA_IN_FL)]
    s = shell(line(HUB, X_HS, x1), lo); skip = lambda x, t: HUBFOOT(x, t) or abs(x - X_H1) < 34
    s = cut(s, ribdrum(HUB, 1428, 1486, DEP - .5, 18), ribdrum(HUB, 1530, 1624, DEP - .5, 18)); s = cut(s, [] if LITE else grid(HUB, 1430, 1484, 18, 3, DEP, 5, skip) + grid(HUB, 1534, 1622, 18, 3, DEP, 5, skip), ring(put(cyl(L.DA_IN / 2 + .3, 1680, 1710, 12), shift(0, L.RA_IN_BC)), L.NA_IN, 180 / L.NA_IN))
    s = cut(s, [rotx(U(ydrill(R_BP + GAP, X_BP, 330, 440), ydrill(R_CON + GAP, X_CON, 330, 440), ydrill(4.3, X_ROD, 330, 440, 12)), t) for t in T_STR], ring(put(cyl(3.3, 1620, 1640, 12), shift(0, 383)), 12, 7.5))
    A("intake_hub_skin", "Hub skin", "Inner wall of the widening passage that slows the air further.", CMC, Proto(s, heat=heatx, finish="machined"), ex=(220, 0, 0), to=["intake_hub_front_bulkhead"])
    # front bulkhead: open spider, bleed air passes through
    a, b = 1488, 1524; f = U(shell(line(HUB, a, b, -DEP - GAP), line(HUB, a, b, -DEP - 6)), rev([(1508, 65), (1512, 65), (1512, R(HUB, 1512) - 12), (1508, R(HUB, 1508) - 12)], N), rev([(1494, R_CT + GAP), (1526, R_CT + GAP), (1526, 63), (1514, 70), (1512, 84), (1508, 84), (1505, 70), (1494, 63)], N))
    win = hull([cyl(16, 1500, 1520, 24).translate((0, 128, 0)), cyl(40, 1500, 1520, 24).translate((0, 296, 0))]); f = U(cut(f, ring(win, 12, 0)), [rotx(cut(hull(np.array([(1500, 72, z) for z in (-1.8, 1.8)] + [(1520, 72, z) for z in (-1.8, 1.8)] + [(1494, 360, z) for z in (-1.8, 1.8)] + [(1520, 360, z) for z in (-1.8, 1.8)], float)), cyl(400, 1480, 1509, 48)), 15 + 30 * k) for k in range(12)])
    f = U(f, [rotx(cut(ydrill(9, X_ROD, 344, 377, 24), cut(cyl(420, 1400, 1600, N), solidof(HUB, 1401, 1599, -DEP - GAP))), t) for t in T_STR], rotx(cyl(16, 1507.97, 1512, 24).translate((0, 200, 0)), 195)); f = cut(f, [rotx(ydrill(4.3, X_ROD, 330, 400, 12), t) for t in T_STR], put(cyl(9.03, 1480, 1540, 24), shift(0, 0, R_CL)))
    A("intake_hub_front_bulkhead", "Hub front spider", "Holds the centre tube and lets bleed air through its windows.", IN625, Proto(f, finish="machined"), ex=(330, 0, 0), to=["intake_hub_skin"])
    f = rev([(X_H2, 389), (X_H2 + 5, 389), (X_H2 + 5, 366), (X_H2 + 1, 356), (X_H2 - 22, 200), (X_H2 - 10, 92), (X_H2 + 5, 82), (X_H2 + 5, R_CT + GAP), (X_H2 - 12, R_CT + GAP), (X_H2 - 14, 84), (X_H2 - 25.5, 200), (X_H2 - 3, 358), (X_H2, 366)], 48)
    f = U(f, [rotx(hull(np.array([(X_H2 - 6, 90, z) for z in (-1.5, 1.5)] + [(X_H2 + 5, 90, z) for z in (-1.5, 1.5)] + [(X_H2 - 23, 200, z) for z in (-1.5, 1.5)] + [(X_H2 + 1, 356, z) for z in (-1.5, 1.5)] + [(X_H2 - 6, 200, z) for z in (-1.5, 1.5)] + [(X_H2 - 1, 356, z) for z in (-1.5, 1.5)], float)), 15 * k) for k in range(0, 24, 2)], [put(bolt(6, 8, "hex", False), M) for M in bolts_at(X_H2 + 5, 383, 12, 7.5)])
    A("intake_hub_rear_bulkhead", "Hub rear bulkhead", "Closes the back of the hub and anchors the centre tube.", IN625, Proto(f, finish="machined"), ex=(480, 0, 0), to=["intake_hub_skin", "intake_centre_tube"])
    # ----- struts and what runs through them
    keep = cut(solidof(COWL, 1400, 1690, -GAP), solidof(HUB, 1401, 1689, GAP)); st = strut_solid([330, R(HUB, 1500) - 2, R(HUB, 1500) + 4, R(HUB, 1500) + 12, 415, 452, 462, 474, 540]); cv = strut_solid([325, 400, 460, 545], 3.0); webs = U(box((1514, 300, -20), (1518, 600, 20)), box((1561, 300, -20), (1565, 600, 20)))
    s = biggest(both(cut(st, cut(cv, webs)), keep)); Ps = Proto(s, heat=lambda v: np.interp(v[:, 0], [1425, 1450, 1500, 1640], [640, 540, 470, 420]), finish="machined"); T = [er(t) for t in T_STR]
    rc = lambda x: float(R(COWL, x)); rh = lambda x: float(R(HUB, x)); hy = rh(X_BP)
    bp = put(U(rev([(hy - 12, 7.4), (float(R(OUT, X_BP)) + 5, 7.4), (float(R(OUT, X_BP)) + 5, R_BP), (hy - 12, R_BP)], 24), tube(16, 8.5, rc(X_BP) + 11.02, rc(X_BP) + 14, 24), [put(cyl(3, rc(X_BP) + 13, rc(X_BP) + 16, 6), rx(90 + 180 * k) @ shift(0, 13.2)) for k in range(2)]), aim((X_BP, 0, 0), (0, 1, 0)))
    cy = float(R(OUT, X_CON)); co = put(U(cut(U(cyl(R_CON, rh(X_CON) - 24, cy + 34, 24)), cyl(3, rh(X_CON) - 25, cy + 30, 12)), tube(8.5, 4.5, rc(X_CON) + 6.42, rc(X_CON) + 9.4, 24), cut(cyl(8, cy + 31, cy + 42, 24), ring(box((cy + 33, 7.3, -1), (cy + 41, 9, 1)), 8))), aim((X_CON, 0, 0), (0, 1, 0)))
    y0 = 344.0; y1 = rc(X_ROD) + 13; rd = put(U(cyl(4, y0 - 1, y1, 16), put(bolt(8, .5, "hex"), shift(y0) @ np.diag([-1., 1, -1, 1]))), aim((X_ROD, 0, 0), (0, 1, 0))); Pb, Pc, Pr = Proto(bp, finish="brushed"), Proto(co, finish="machined"), Proto(rd, finish="machined")
    for k, t in enumerate(T_STR):
        M = rx(t); e = lambda x, r: (x, *(T[k] * r)[1:]); i = k + 1
        A(f"intake_strut_{i}", f"Inlet strut {i}", "Hollow streamlined arm that ties the hub to the cowl.", NB, Ps, M, ex=e(220, 160), to=["intake_hub_skin", "intake_cowl_inner_aft"]); A(f"intake_bleed_pipe_{i}", f"Bleed pipe {i}", "Carries the slow air sucked from the spike out through a strut.", IN625, Pb, M, ex=e(220, 420), to=["intake_hub_skin", "intake_cowl_inner_aft"])
        A(f"intake_service_tube_{i}", f"Service tube {i}", "Protected way through a strut for a cable or a helium line.", IN625, Pc, M, ex=e(220, 520), to=["intake_hub_skin", "intake_cowl_inner_aft"]); A(f"intake_strut_bolt_{i}", f"Strut tie bolt {i}", "Clamps the hub, the strut and the cowl together.", IN625, Pr, M, ex=e(220, 50), to=["intake_hub_front_bulkhead", "intake_cowl_inner_aft"])
    # jumper lines inside the hub
    ya = rh(X_CON) - 24; j1 = sweep(np.vstack([[(1556, 0, R_CL)], smooth([(1558, 0, R_CL), (1566, 0, R_CL), (1580, 0, R_CL + 8), (1589, 0, R_CL + 28), (1591, 0, R_CL + 60), (1590, 0, 220), (1581, 0, ya - 40), (X_CON, 0, ya - 12), (X_CON, 0, ya)], 14)]), 6, 4, 16)
    j1 = U(j1, put(tube(12, 4, 0, 9, 6), shift(1556, 0, R_CL)), put(tube(9, 4, 0, 8, 6), aim((X_CON, 0, ya), (0, 0, -1)))); A("intake_coolant_link", "Tip coolant link pipe", "Joins the helium line in the strut to the tip cooling tube.", IN625, Proto(j1), ex=(420, 0, 330), to=["intake_coolant_fixed_tube", "intake_service_tube_2"])

LV = (1466.0, 1530.0); LW = (9.55, 27.95)                                        # louvre openings: x range, angles from the strut line
def ring_frame(a, b, nh, hole=.27, notch=True, wall=2.6, back=False):
    """Channel-section hoop between the two cowl skins with lightening holes."""
    m = b - 2.6 if back else a; w = 2.6; T_ = line(OUT, a, b, -SK - GAP); B_ = line(COWL, a, b, SK + GAP) if not back or b > 1500 else [(a, R(COWL, 1439.8) + SK + GAP), (1439.8, R(COWL, 1439.8) + SK + GAP)] + line(COWL, 1440.2, b, SK + GAP); s = shell(T_, B_); o0 = a - 5 if back else a + w; o1 = b - w if back else b + 5
    s = cut(s, shell(line(OUT, o0, o1, -SK - 3), line(COWL, o0, o1, SK + 3))); rm = .5 * (R(OUT, m) + R(COWL, m)); h = R(OUT, m) - R(COWL, m) - 2 * SK
    s = cut(s, ring(hull([rotx(put(cyl(h * hole, a - 1, b + 1, 12), shift(0, rm)), u_) for u_ in (-2.4, 2.4)]), nh, 180 / nh)) if nh else s
    return cut(s, [rotx(cut(box((a - 1, R(OUT, a) - SK - 5.46, -13), (b + 1, 700, 13)), []), 60 * k) for k in range(6)]) if notch else s

def cowl(A):
    lp = shell(line(OUT, L.X_LIP, 1180), line(COWL, L.X_LIP, 1180)); lp = cut(lp, shell(line(OUT, 1136, 1181, -SK), line(COWL, 1136, 1181, SK)), screws(OUT, [(1171, t) for t in rowt(48, 3.75)], 2.4)); sec = biggest(both(lp, cut(wedge(0, 60, 1000, 1300, 300, 600), rotx(box((900, 0, -1), (1400, 700, .25)), 0), rotx(box((900, 0, -.25), (1400, 700, 1)), 60)))); Pl = Proto(sec, heat=heatlip, finish="machined")
    for k in range(6): d = er(30 + 60 * k); A(f"intake_cowl_lip_{k+1}", f"Cowl lip, segment {k+1}", "Razor-thin edge that splits off exactly the air the engine needs.", NB, Pl, rx(60 * k), ex=(-420, *(d * 60)[1:]), to=["intake_cowl_frame_1"])
    f1 = shell(line(OUT, 1158, XF1[1], -SK - GAP), line(COWL, 1158, XF1[1], SK + GAP)); f1 = cut(f1, shell(line(OUT, 1184, 1203, -SK - 3), line(COWL, 1184, 1203, SK + 3)), [rotx(box((1187, R(OUT, 1190) - SK - 5.45, -13), (1203, 700, 13)), 60 * k) for k in range(6)])
    ff = lambda *a, **k: Proto(ring_frame(*a, **k), finish="machined")
    A("intake_cowl_frame_1", "Cowl lip ring", "Holds the six lip segments in a perfect circle.", IN625, Proto(f1, finish="machined"), ex=(-300, 0, 0), to=["intake_cowl_inner_front"]); A("intake_cowl_frame_2", "Cowl front hoop", "Keeps the front of the cowl round.", IN625, ff(*XF2, 24), ex=(-190, 0, 0), to=["intake_cowl_inner_front"])
    f3 = ring_frame(*XF3, 0, back=True); xb = XF3[1] - 2.6; h3 = [put(cyl(13, 1420, 1455, 12), rx(t) @ shift(0, R(OUT, 1448) - 37)) for t in rowt(24, 7.5) if abs((t - 30 + 30) % 60 - 30) > 5]
    f3 = U(cut(f3, h3), [rotx(cyl(17, xb - 3, xb + 1, 24).translate((0, R_ACT, 0)), t) for t in T_STR]); f3 = cut(f3, [rotx(cyl(12.3, 1400, 1460, 24).translate((0, R_ACT, 0)), t) for t in T_STR]); XFACE = xb - 3
    A("intake_cowl_frame_3", "Cowl middle hoop", "Joins the front and rear skins and carries the bleed door motors.", IN625, Proto(f3, finish="machined"), ex=(-60, 0, 0), to=["intake_cowl_inner_aft", "intake_cowl_inner_front"])
    A("intake_cowl_frame_4", "Cowl rear hoop", "Stiffens the cowl where the passage is widest.", IN625, ff(*XF4, 24, .24), ex=(120, 0, 0), to=["intake_cowl_inner_aft"]); A("intake_cowl_frame_5", "Cowl closing ring", "Closes the back of the space between the two skins.", IN625, ff(1634.0, 1650.0, 24, .2, back=True), ex=(180, 0, 0), to=["intake_cowl_inner_aft"])
    # inner skins
    xj = 1440.0; s = shell(line(COWL, 1180.4, xj - .2, SK), line(COWL, 1180.4, xj - .2)); DW = 5.0; D0, D1 = 1335.0, 1395.0
    op = wedge(-DW, DW, D0, D1, 380, 470); lug = lambda z: rotx(both(cut(hull([box((1328, 400, z - 2), (1345, 408, z + 2)), put(cyl(5, z - 2, z + 2, 16), aim((1337, R(COWL, 1337) + 12, 0), (0, 0, 1)))]), hull([put(cyl(2.55, z - 3, z + 3, 16), aim((1337, R(COWL, 1337) + 12 + q, 0), (0, 0, 1))) for q in (0, 20)])), cut(cyl(500, 1320, 1360, N), solidof(COWL, 1319, 1361, SK - .5))), 0)
    s = cut(s, [rotx(op, t) for t in T_STR]); LG = U(lug(41), lug(-41)); s = U(s, [rotx(LG, t) for t in T_STR])
    A("intake_cowl_inner_front", "Cowl inner skin, front", "Smooth outer wall of the narrowest part of the air passage.", CMC, Proto(s, heat=heatcowl, finish="machined"), ex=(-120, 0, 0), to=["intake_cowl_frame_1", "intake_cowl_frame_3"])
    x1 = L.XA; yb = lambda x: float(R(COWL, x)) + 11; boss = U(ydrill(17, X_BP, 440, yb(X_BP)), ydrill(9, X_CON, 440, yb(X_CON) - 4.6), ydrill(9, X_ROD, 440, yb(X_ROD) + 5)); s = shell(line(COWL, xj + .2, 1682, SK) + [(1688, 547), (1688, L.RA_FL - 1), (1689, L.RA_FL), (x1 - 1, L.RA_FL), (x1, L.RA_FL - 1)], line(COWL, xj + .2, x1))
    s = U(s, cut(U([rotx(boss, t) for t in T_STR]), solidof(COWL, 1401, 1699, SK - .5))); RK = [60, 180, 300]; s = U(s, [rotx(cut(cbox((1655, 520, -13), (1685, 548, 13), 1), solidof(COWL, 1601, 1699, SK - .5)), t) for t in RK])
    s = cut(s, [rotx(U(ydrill(R_BP + GAP, X_BP, 400, 560), ydrill(R_CON + GAP, X_CON, 400, 560), ydrill(4.03, X_ROD, 400, rc_(X_ROD) + 14, 16)), t) for t in T_STR], ring(put(cyl(L.DA / 2 + .3, 1680, 1710, 12), shift(0, L.RA_BC)), L.NA, 180 / L.NA), [rotx(box((1657.5, 500, -5), (1682.5, 560, 5)), t) for t in RK])
    A("intake_cowl_inner_aft", "Cowl inner skin, rear", "Outer wall of the widening passage; its flange bolts to the air cooler.", NB, Proto(s, heat=heatcowl, finish="machined"), ex=(60, 0, 0), to=["intake_strut_1"])
    # bleed doors, rods, drives (built at angle 0, turned to each strut line)
    HY = R(COWL, 1337) + 12; d = both(shell(line(COWL, D0 + .5, D1 - .5, SK), line(COWL, D0 + .5, D1 - .5)), wedge(-DW + .08, DW - .08, D0, D1, 380, 470)); ribs = [box((D0 + 1, 395, z - 1.2), (D1 - 3, R(COWL, 1390) + 9, z + 1.2)) for z in (-28, -12, 12, 28)]; horn = [hull([box((D0 + 20, 400, z - 2), (D1 - 5, 420, z + 2)), put(cyl(5.5, z - 2, z + 2, 16), aim((X_HORN, R_ACT, 0), (0, 0, 1)))]) for z in (-6, 6)]
    slot_ = hull([put(cyl(3.05, -9, 9, 16), aim((X_HORN + q, R_ACT, 0), (0, 0, 1))) for q in (0, 20)]); top = cut(cyl(500, 1300, 1420, N), solidof(COWL, 1299, 1421, SK - .5))
    d = U(d, both(U(ribs, cut(U(horn), slot_), [hull([box((1336.5, 395, z - 2), (1350, 409, z + 2)), put(cyl(4.5, z - 2, z + 2, 16), aim((1337, HY, 0), (0, 0, 1)))]) for z in (-28, 28)]), cut(top, box((1300, 0, -100), (1332, 700, 100)))), put(cyl(2.5, -44, 44, 16), aim((1337, HY, 0), (0, 0, 1)))); Pd = Proto(d, heat=heatcowl, finish="machined")
    rr = put(U(cyl(4, X_HORN - R_ACT * 0, 1416, 16), put(cyl(6, -3.9, 3.9, 16), shift(X_HORN) @ aim((0, 0, 0), (0, 0, 1))), put(cyl(3, -8, 8, 16), shift(X_HORN) @ aim((0, 0, 0), (0, 0, 1)))), shift(0, R_ACT)); Prd = Proto(rr, finish="polished")
    ab = U(tube(12, 4.05, 1396, XFACE + 12, 24), tube(17, 8, XFACE - 5, XFACE, 24), rev([(XFACE + 11, 0), (1462, 0), (1462, 9), (1460, 12), (XFACE + 11, 12)], 24), [tube(13.2, 11, 1399 + 5 * i, 1401.5 + 5 * i, 24) for i in range(6)], ring(put(cyl(1.8, XFACE - 7, XFACE - 4, 6), shift(0, 14.4)), 6)); Pa = Proto(put(cut(ab, cyl(4.05, 1390, 1425, 24)), shift(0, R_ACT)), finish="machined")
    for k, t in enumerate(T_STR):
        M = rx(t); i = k + 1; e = lambda x, r: (x, *(er(t) * r)[1:]); A(f"intake_bleed_door_{i}", f"Bleed door {i}", "Opens to let extra air escape when the engine cannot swallow it all.", NB, Pd, M, ex=e(-120, 90), to=["intake_cowl_inner_front"])
        A(f"intake_door_rod_{i}", f"Bleed door rod {i}", "Pushes its bleed door open.", IN625, Prd, M, ex=e(-90, 150), to=[f"intake_bleed_door_{i}", f"intake_door_drive_{i}"]); A(f"intake_door_drive_{i}", f"Bleed door drive {i}", "Small helium-driven piston that moves one bleed door.", IN625, Pa, M, ex=e(-60, 150), to=["intake_cowl_frame_3"])
    # joint rails
    r_ = lambda d0, d1, z: both(sector(line(OUT, 1190, 1648, d1) + line(OUT, 1190, 1648, d0)[::-1], -3.75, 3.75), box((1100, 300, -z), (1700, 700, z))); rail = U(r_(-SK - GAP - 2.4, -SK - GAP, 11.5), r_(-SK - GAP - 5.4, -SK - GAP - 2, 1.6)); Pj = Proto(rail, finish="machined")
    for k in range(6): A(f"intake_cowl_rail_{k+1}", f"Cowl joint rail {k+1}", "Backs the seam between two outer panels.", IN625, Pj, rx(60 * k), ex=(-60, *(er(60 * k) * 150)[1:]), to=["intake_cowl_frame_2", f"intake_cowl_panel_front_{k+1}"])
    # outer panels
    side = lambda x0, x1: cut(wedge(0, 60, x0, x1, 300, 620), box((900, 0, -1), (1800, 700, .3)), rotx(box((900, 0, -.3), (1800, 700, 1)), 60)); W = 60.0
    def panel(a, b, rows, ribs, extra=()): p = sector(line(OUT, a, b) + line(OUT, a, b, -SK)[::-1], 0, 60); p = both(p, side(a - 5, b + 5)); p = cut(p, list(extra)); return U(cut(p, screws(OUT, rows)), [both(rotx(both(sector(line(OUT, u, v, -SK + .4) + line(OUT, u, v, -SK - 7)[::-1], -3.75, 3.75), box((1100, 300, -1.2), (1700, 700, 1.2))), t) if False else rotx(both(sector(line(OUT, u, v, -SK + .4) + line(OUT, u, v, -SK - 7)[::-1], -3.75, 3.75), box((1100, 300, -1.2), (1700, 700, 1.2))), t), side(a, b)) for u, v, t in ribs])
    edge = lambda a, b, n: [(x, t) for x in np.linspace(a, b, n) for t in (0.9, 59.1)]; PF = (1180.4, 1440.8 - 1.0); a = np.linspace(4, 56, 14); aa = np.r_[a[:6], a[8:]]
    rows = edge(1208, 1422, 12) + [(1192, t) for t in a] + [(1297, t) for t in a] ; pf = panel(*PF, rows, [(u, v, t) for u, v in ((1206, 1284), (1310, 1428)) for t in (10, 20, 40, 50)])
    def plate(x0, x1, t, w, h=1.3, rr=14): xm = .5 * (x0 + x1); sl = sector(line(OUT, x0 - 4, x1 + 4, h) + line(OUT, x0 - 4, x1 + 4, -.6)[::-1], t - 11.25, t + 11.25); return both(sl, put(prism(rrect(w, x1 - x0, rr, 3), 300, 700), aim((xm, 0, 0), er(t), (1, 0, 0)) @ rx(90)))
    def ribp(x0, x1, h, t0, t1): return both(sector(line(OUT, x0, x1, -.6) + [(x1, R(OUT, x1) + h * .5), (x1 - 1.5, R(OUT, x1 - 1.5) + h), (x0 + 1.5, R(OUT, x0 + 1.5) + h), (x0, R(OUT, x0) + h * .5)], 0, 60), wedge(t0, t1, x0 - 1, x1 + 1, 300, 700)) if False else both(rev(line(OUT, x0, x1, -.6) + [(x1, R(OUT, x1) + h * .5), (x1 - 1.5, R(OUT, x1 - 1.5) + h), (x0 + 1.5, R(OUT, x0 + 1.5) + h), (x0, R(OUT, x0) + h * .5)], N, 60, 0), wedge(t0, t1, x0 - 1, x1 + 1, 300, 700))
    groove = lambda x0, x1, t: rotx(both(sector(line(OUT, x0, x1, 2) + line(OUT, x0, x1, -.7)[::-1], -3.75, 3.75), box((1000, 300, -.6), (1800, 700, .6))), t); ringg = lambda x, t0, t1: both(rev(line(OUT, x - .6, x + .6, 2) + line(OUT, x - .6, x + .6, -.7)[::-1], N, 60, 0), wedge(t0, t1, x - 3, x + 3, 300, 700))
    pf = cut(pf, [groove(1222, 1318, 30), groove(1222, 1424, 3.75), groove(1222, 1424, 56.25)], ringg(1222, 3.75, 56.25)); pf = cut(pf, screws(OUT, [(x, 30 + d_) for x in (1228, 1258, 1274, 1290) for d_ in (-1, 1)] + [(1257, t) for t in np.linspace(6, 54, 11) if abs(t - 30) > 2]))
    HT = (15.0, 45.0); hs_ = []
    for t in HT:
        for dx, dt in ((-37, 4.6), (-37, 0), (-37, -4.6), (37, 4.4), (37, 0), (37, -4.4), (0, 5.4), (0, -5.4)): hs_.append((1371 + dx, t + dt))
    pf = U(pf, cut(U([plate(1325, 1417, t, 118) for t in HT]), screws((OUT[0], OUT[1] + 1.3), hs_, 3.6)), [ribp(1240, 1248, 3, a_, b_) for a_, b_ in ((.5, 59.5),)], [ribp(1304, 1311, 3, a_, b_) for a_, b_ in ((.5, 59.5),)]); Pf = Proto(pf, heat=heatcowl, finish="brushed")
    lo_ = [wedge(30 + s_ * 18.75 - 9.2, 30 + s_ * 18.75 + 9.2, *LV, 400, 620) for s_ in (-1, 1)]; PR = (1440.4, 1650.0); hole = [rotx(ydrill(13, X_BP, 500, 620), 30), rotx(ydrill(8.6, X_CON, 500, 620), 30)]
    rows = edge(1458, 1642, 11) + [(1601, t) for t in aa] + [(1643, t) for t in a]; pr = panel(*PR, rows, [(1614, 1632, t) for t in (10, 20, 40, 50)] + [(1543, 1590, t) for t in (10, 20, 40, 50)], lo_ + hole)
    dbl = [cut(both(sector(line(OUT, LV[0] - 9, LV[1] + 9, 1.4) + line(OUT, LV[0] - 9, LV[1] + 9, -.6)[::-1], 0, 60), wedge(30 + s_ * 18.75 - 10.4, 30 + s_ * 18.75 + 10.4, LV[0] - 10, LV[1] + 10, 400, 700)), wedge(30 + s_ * 18.75 - 9.2, 30 + s_ * 18.75 + 9.2, *LV, 400, 720)) for s_ in (-1, 1)]
    pr = U(pr, cut(U(dbl), screws((OUT[0], OUT[1] + 1.4), [(x, 30 + s_ * 18.75 + d_) for s_ in (-1, 1) for x in (LV[0] - 4.5, LV[1] + 4.5) for d_ in (-9, -4.5, 0, 4.5, 9)], 2.0)), [ribp(1552, 1560, 4, a_, b_) for a_, b_ in ((.5, 25), (35, 59.5))], [ribp(1571, 1578, 4, a_, b_) for a_, b_ in ((.5, 25), (35, 59.5))]); Pr_ = Proto(pr, heat=heatcowl, finish="brushed")
    # louvre cassette, built around angle 0
    q0, q1 = -9.2, 9.2; u0, u1 = LV; under = lambda d0, d1: sector(line(OUT, u0 - 8, u1 + 8, d1) + line(OUT, u0 - 8, u1 + 8, d0)[::-1], -11.25, 11.25); fr = cut(both(under(-SK - GAP - 4, -SK - GAP), wedge(q0 - .7, q1 + .7, u0 - 9, u1 + 9, 400, 620)), wedge(q0 + .3, q1 - .3, u0 + 1.5, u1 - 1.5, 400, 620)); mull = both(under(-SK - 9, -.05), box((u0 + .5, 400, -2), (u1 - .5, 700, 2))); V = [fr, mull]
    for i in range(6):
        x = u0 + 3 + 10.2 * i; r0 = float(R(OUT, x + 9)); r1 = float(R(OUT, x)); V.append(both(sector([(x, r1 - 10), (x + 1.6, r1 - 10.4), (x + 9.4, r0 - .6), (x + 8.2, r0 - .05), (x + 6.6, r0 - .3)], -11.25, 11.25), wedge(q0 + .12, q1 - .12, u0 + .5, u1 - .5, 400, 620)))
    for sd in (-1, 1): V.append(both(under(-SK - 11, -SK - GAP), rotx(box((u0 + .2, 400, -1.3), (u1 - .2, 700, 1.3)), sd * (q1 - .02))))
    lv = U(V); Pv = Proto(lv, finish="machined")
    # blister fairing over each strut line: built on angle 0
    def bl(off, x0, x1, dz=0.0):
        X = np.r_[x0 + (1440 - x0) * np.linspace(0, 1, 15) ** 1.35, np.linspace(1456, x1, 11)]; rg = []
        for x in X:
            u = np.clip((x - 1318) / 230, 0.0, 1); g = np.sin(u * np.pi / 2) ** 1.25; h = max(35 * g - off, .3); w = max(3 + 27 * np.sin(u * np.pi / 2) ** .8 - off, 1.0); b = np.sin(np.linspace(-90, 90, 17) * D2R); rb_ = float(R(OUT, x)); z = w * b; y = rb_ + h * (1 - np.abs(b) ** 2.6) ** .75; rg.append(np.vstack([np.stack([np.full(17, x), y, z], 1), [(x, rb_ - 14, w), (x, rb_ - 14, -w)]]))
        return skin(rg)
    ou_ = bl(0, 1318, 1616); f = cut(ou_, bl(2.0, 1345, 1620)); f = cut(f, solidof(OUT, 1300, 1649, GAP), ydrill(8.3, X_CON, 560, 620, 24), box((1613, 560, -60), (1630, 700, 60))); pad = both(cut(U(ydrill(13, X_CON, 560, float(R(OUT, X_CON)) + 36.4, 24)), ydrill(8.3, X_CON, 500, 640, 24)), cut(cyl(700, 1500, 1650, 48), solidof(OUT, 1499, 1649, 29))); f = biggest(U(f, pad)); f = cut(f, [put(cbox((-7, -20, -1.6), (7, 40, 1.6), .5), aim((1500 + 16 * i, 0, 0), (0, 1, 0)) @ shift(float(R(OUT, 1500 + 16 * i)) + 14)) for i in range(0)]); Pfr = Proto(f, heat=heatcowl, finish="brushed")
    so = (OUT[0], OUT[1] + 2.2); stp = both(rev([(1428, float(R(OUT, 1428)) + GAP)] + [(1428, float(R(OUT, 1428)) + 1.4), (1430, float(R(OUT, 1430)) + 2.2)] + line(OUT, 1431, 1449, 2.2) + [(1450, float(R(OUT, 1450)) + 2.2), (1452, float(R(OUT, 1452)) + 1.4)] + line(OUT, 1428.01, 1452, GAP)[::-1], N, 60, -30), wedge(-25.4, 25.4, 1420, 1460, 300, 700)); stp = cut(stp, screws(so, [(x, t) for x in (1434.5, 1446) for t in np.linspace(-24, 24, 17)], 2.7, .5)); Pst = Proto(stp, finish="machined")
    for k in range(6):
        M = rx(60 * k); t = 30 + 60 * k; i = k + 1; e = lambda x, r, tt=t: (x, *(er(tt) * r)[1:])
        A(f"intake_cowl_panel_front_{i}", f"Cowl front panel {i}", "Smooth outer skin just behind the lip.", IN625, Pf, M, ex=e(-80, 260), to=["intake_cowl_frame_2", "intake_cowl_frame_3"], cover=i in (4, 5)); A(f"intake_cowl_panel_rear_{i}", f"Cowl rear panel {i}", "Outer skin with openings for the louvres.", IN625, Pr_, M, ex=e(80, 260), to=["intake_cowl_frame_4", "intake_cowl_frame_5"], cover=i in (4, 5))
        A(f"intake_fairing_{i}", f"Bleed outlet fairing {i}", "Streamlined cover that turns the bleed air backwards.", NB, Pfr, rx(t), ex=e(0, 420), to=[f"intake_cowl_panel_front_{i}", f"intake_cowl_panel_rear_{i}"], cover=i in (4, 5))
        A(f"intake_cowl_strap_{i}", f"Cowl joint strap {i}", "Covers the seam between the front and rear panels.", IN718, Pst, M, ex=(0, *(er(60 * k) * 330)[1:]), to=[f"intake_cowl_panel_front_{i}", f"intake_cowl_panel_rear_{i}"], cover=i in (4, 5))
        for j, s_ in enumerate((-1, 1)): n = 2 * k + j + 1; A(f"intake_louvre_{n}", f"Spill louvre {n}", "Lets spare air slip out along the cowl.", NB, Pv, rx(t + 18.75 * s_), ex=e(80, 200, t + 18.75 * s_), to=[f"intake_cowl_panel_rear_{i}"], cover=i in (4, 5))
    # ----- sensor rakes
    bs = float(548); bld = np.array([(x, z) for x, z in airfoil(20, .22, 0, 9)]); rk = skin([np.stack([bld[:, 0] + 1660, np.full(len(bld), y), bld[:, 1]], 1) for y in (447, 548.5)]); rk = U(rk, cbox((1654.5, bs, -13), (1684, bs + 5, 13), .8), [put(cyl(1.7, 1658.4, 1666, 8), shift(0, 457 + 18 * i)) for i in range(5)], ydrill(6, 1669, bs + 4, bs + 14, 6), ydrill(4, 1669, bs + 13, bs + 20, 12), [ydrill(2.6, 1669 + a_, bs + 4, bs + 7.5, 6, z_) for a_ in (-10, 10) for z_ in (-9, 9)])
    Prk = Proto(rk, finish="machined")
    for k, t in enumerate(RK): A(f"intake_sensor_rake_{k+1}", f"Air sensor rake {k+1}", "Measures the pressure of the air just before the cooler.", IN625, Prk, rx(t), ex=(120, *(er(t) * 420)[1:]), to=["intake_cowl_inner_aft"])
    # ----- small lines round the rear of the cowl: three pressure pipes and three cable bundles, each a third of the circle
    ro_ = lambda x: float(R(OUT, x)); third = cut(cyl(700, 1500, 1700, 48), wedge(60 - .003, 300 + .003, 1490, 1710, 0, 900)); arc = lambda x, r: np.array([pol(x, r, t) for t in np.arange(-64, 64.1, 4)])
    def clip(x, r, rt, t): return rotx(U(cbox((x - rt - 2, ro_(x) - 6, -4), (x + rt + 2, r + 1, 4), .8), put(cyl(rt + 2, -4, 4, 16), aim((x, r, 0), (0, 0, 1))), cbox((x - rt - 13, ro_(x) - 6, -5), (x, ro_(x - rt - 8) + 2.6, 5), .8), put(bolt(4, .5, "hex", False), aim((x - rt - 8, ro_(x - rt - 8) + 2.6, 0), (0, 1, 0)))), t)
    xp, rp_ = 1641.5, 580.0; pp = U(both(sweep(arc(xp, rp_), 3.2, 0, 8), third), [rotx(put(tube(5.5, 2, -8, 8, 6), aim((xp, rp_, 0), (0, 0, 1))), 0) for _ in (0,)], [clip(xp, rp_, 3.2, t) for t in (-52, -40, -20, -8, 14, 40, 52)], [both(put(cyl(5.5, -11, 11, 6), aim(pol(xp, rp_, t), et(t))), third) for t in (-60, 60)], sweep(smooth([(xp, rp_, 0), (1649, 582, 0), (1659, 581.5, 0), (1666.5, 578, 0), (1669, 573.5, 0), (1669, 569, 0)], 7), 3.0, 0, 8), ydrill(5, 1669, 568, 575, 6))
    pp = cut(pp, solidof(OUT, 1500, 1649.95, GAP)); Pp = Proto(pp); xh, rh_ = 1627.0, 580.5; hz = [both(sweep(arc(xh, rh_), 4.2, 0, 8), third)] + [both(put(cyl(6.2, -10, 10, 12), aim(pol(xh, rh_, t), et(t))), third) for t in (-60, 60)] + [rotx(cbox((1619.5, ro_(1625) - 6, -5), (1634.5, rh_ + 1, 5), .8), t) for t in (-46, -34, -14, 7, 20, 34, 46)] + [put(cyl(5.2, -2, 2, 8), aim(pol(xh, rh_, t), et(t))) for t in range(-56, 57, 7)]
    for t in (-18, 42):
        y = ro_(1590) + 13; hz += [rotx(U(cbox((1580, y - 19, -8), (1602, y + 2, 8), 1), put(U(cyl(7, 1578, 1604, 16), [tube(8, 6, 1580 + 5 * i, 1582.5 + 5 * i, 16) for i in range(3)], cone(6, 4, 1604, 1611, 16)), shift(0, y))), t), sweep(smooth([pol(1608, y, t), pol(1614, y + 2, t + .3), pol(1621, 580, t + 1.1), pol(1626, 582, t + 2.2), pol(xh, rh_ + 1, t + 3.4)], 6), 3.4, 0, 8)]
    hz = cut(U(hz), solidof(OUT, 1500, 1649.95, GAP)); Ph = Proto(hz)
    for k, t in enumerate(RK):
        e = tuple([60.0] + list((er(t) * 520)[1:])); A(f"intake_pressure_pipe_{k+1}", f"Pressure sensing pipe {k+1}", "Carries the pressure felt by a rake to the engine's sensors.", IN625, Pp, rx(t), ex=e, to=[f"intake_sensor_rake_{k+1}"]); A(f"intake_harness_{k+1}", f"Cowl cable bundle {k+1}", "Carries the signals of the cowl sensors.", GLA, Ph, rx(t), ex=(110, *e[1:]), to=[f"intake_cowl_panel_rear_{k*2+1}"])

rc_ = lambda x: float(R(COWL, x))
def _make():
    parts = []
    def A(id, name, fn, mat, proto, M=None, ex=(0, 0, 0), to=(), cover=False): parts.append(Part(id, name, G, fn, mat, proto, M, tuple(float(v) for v in ex), list(to), cover))
    spike(A); hub(A); cowl(A); return parts
def build():
    """Full detail, plus a lighter twin of the big parts for the web model (fewer facets, no screw sockets)."""
    global N, LITE
    parts = _make(); N0 = N
    try: N, LITE = 60, True; lite = _make()
    finally: N, LITE = N0, False
    for p, q in zip(parts, lite):
        if q.proto.solid.num_tri() < .9 * p.proto.solid.num_tri() and len(q.proto.solid.decompose()) == 1: p.proto.light = q.proto.solid
    return parts

# ---------- what each kind of part is for, and the order in which it goes together (src/why/intake.json is written from this)
MATWHY = {IN625: "This nickel alloy resists hot air and can be formed and welded. The air here reaches about 1,250 K by calculation, close to its limit, so it has little to spare.", IN718: "This nickel alloy is very strong and sits where the air is cooler or helium flows past.", NB: "Niobium keeps its strength in the hottest air; it needs a protective coating so that it does not burn away.", CMC: "Ceramic composite stands more heat than any metal here and weighs little.", "Silicon nitride": "This ceramic slides and rolls without oil and stands the heat of the bleed air.", TI: "Light, and placed behind the closed rear wall, away from the hot air.", BRG: "Hard bearing steel resists wear; it must be kept cool, which is the job of the helium returning from the tip.", CU: "Copper alloy moves heat and current well.", GRA: "Shown as graphite; magnets are set in the rotor.", "Glass-fibre sleeve": "A glass-fibre sleeve protects the wires better than rubber."}
def why():
    import re
    out = {}; n = [0]; mats = {p.id: p.material for p in _make()}
    def F(fam, match, purpose, fits, design, rej, mat, dims, cond, frm, seats, bench=""):
        n[0] += 1; out[fam] = dict(match="^intake_" + match + "$", purpose=purpose, how_it_fits=fits, why_this_design=design, rejected=[dict(option=a, why_not=b) for a, b in rej], material_why=mat, dimensions={k: (round(float(v), 2) if not isinstance(v, int) else v) for k, v in dims.items()}, conditions_wanted=cond, assembly=dict(order=n[0], arrives_from=frm, seats_on=["intake_" + q for q in seats], bench=bench))
    X, B, OUTW, INW = [1, 0, 0], [-1, 0, 0], "local +y", "local -y"; ti = "Titanium is light and strong at the moderate heat found here."; ni = "This nickel alloy stays strong when hot air heats it."; st = "Hard bearing steel resists wear."; P_, T_, Q_ = "pressure", "temperature", "load"
    F("hub skin", "hub_skin", "Inner wall of the widening air passage.", "Carries both hub bulkheads and all six struts; without it the spike has no foundation.", "Thin skin with triangular ribs: stiff but light. Its rear flange bolts to the air cooler.", [("thick plain wall", "about twice the metal for the same stiffness")], ti, dict(wall_mm=3, rib_depth_mm=DEP, flange_holes=L.NA_IN, rear_radius_mm=L.RA_IN), [P_, T_, Q_], X, [])
    F("seal retaining ring", "seal_retainer", "Traps the sliding seal and bridges the joint behind the nose ring.", "Sits inside the front of the hub skin; without it the seal would slide out.", "A plain ring slipped in from behind.", [("closed groove in one piece", "a solid ceramic ring could not be put into it")], ti, dict(outer_radius_mm=344, wall_mm=344 - R_SL - .6), [P_], X, ["hub_skin"])
    F("sliding seal", "spike_seal", "Stops air slipping past the moving sleeve.", "Rides on the polished sleeve between the nose ring and its retainer.", "One hard ceramic ring: simple and dry.", [("graphite ring", "burns away in air this hot")], "Graphite slides without oil.", dict(bore_radius_mm=R_SL + GAP, width_mm=9), [P_, T_, "speed"], B, ["seal_retainer"])
    F("hub nose ring", "hub_nose_ring", "Fixed ring into which the spike slides.", "Closes the front of the hub and covers the seal.", "Separate from the hub skin so the seal can be changed.", [("one piece with the hub", "the seal would be trapped")], ni, dict(running_gap_mm=.6, length_mm=X_HS - X_NOSE), [P_, T_], B, ["hub_skin", "seal_retainer"])
    F("hub front spider", "hub_front_bulkhead", "Holds the middle of the centre tube.", "Rim sits in the hub skin; the strut bolts pass through it, so the load goes straight to the struts.", "Twelve large windows let the bleed air pass.", [("solid plate", "it would block the bleed air")], ti, dict(windows=12, bore_radius_mm=R_CT), [Q_], X, ["hub_skin"])
    F("strut", "strut_\\d", "Ties the hub to the cowl across the air passage.", "Stands on the hub and carries the cowl; without the struts the whole spike would fall away.", "Six thin, swept, hollow shapes give little drag and leave room for a pipe, a cable and a bolt inside.", [("three thicker struts", "each would block and disturb the air more")], ni, dict(count=6, wall_mm=3, thickness_percent=17.2), [P_, T_, Q_], OUTW, ["hub_skin"])
    F("rear inner cowl skin", "cowl_inner_aft", "Outer wall of the widening passage, with the flange to the cooler.", "Slides over the struts from the front and bolts to the cooler casing.", "It widens steadily so the air slows without breaking away.", [("a sudden step", "the air would tumble and lose pressure")], ni, dict(wall_mm=SK, bore_radius_mm=L.RA_OUT, flange_holes=L.NA), [P_, T_, Q_], B, ["strut_1"])
    F("cowl closing ring", "cowl_frame_5", "Closes the rear of the cowl space.", "Sits on the inner skin and holds the rear panels.", "Channel-shaped hoop: stiff for its weight.", [("solid ring", "far heavier")], ti, dict(wall_mm=2.6, holes=24), [Q_], B, ["cowl_inner_aft"])
    F("cowl rear hoop", "cowl_frame_4", "Keeps the widest part of the cowl round.", "Bridges the two skins.", "Must slide on before the pipes that stand up through the skin.", [("split hoop", "loses stiffness and needs more bolts")], ti, dict(wall_mm=2.6), [Q_], B, ["cowl_inner_aft"])
    F("strut tie bolt", "strut_bolt_\\d", "Clamps hub, strut and cowl together.", "Its head sits on the front spider and its thread in the cowl.", "One long bolt inside each strut keeps the outside smooth.", [("bolt heads in the air passage", "they would disturb the air")], "Heat-proof fastener steel.", dict(diameter_mm=8, count=6), [Q_], INW, ["hub_front_bulkhead", "cowl_inner_aft"])
    F("bleed pipe", "bleed_pipe_\\d", "Carries slow air from inside the spike out through a strut.", "Its collar rests on the rear cowl skin; its end opens under the outlet fairing.", "Straight, so it drops in from outside in one move.", [("pipe bent rearwards", "it could not pass the closed hoop")], "Easy to form and proof against hot air.", dict(bore_mm=14.8, wall_mm=R_BP - 7.4, count=6), [P_, T_], OUTW, ["cowl_inner_aft", "hub_skin"])
    F("service tube", "service_tube_\\d", "Safe way through a strut for a cable or helium.", "Rests on the cowl skin; the helium link joins the lower end of one of them.", "Six alike: one kind of part to make, and spare ways remain.", [("cables loose in the strut", "they would chafe")], "Stainless steel does not rust.", dict(bore_mm=6, wall_mm=R_CON - 3, count=6), [T_], OUTW, ["cowl_inner_aft"])
    F("fixed coolant tube", "coolant_fixed_tube", "Feeds helium to the sliding tube.", "Held by the front spider and a clip.", "A tube within a tube follows the spike without a hose.", [("flexible hose", "would flap inside the spike")], "Easy to form and does not rust.", dict(bore_mm=14.7, wall_mm=9 - 7.35), [P_, T_], X, ["hub_front_bulkhead"])
    F("coolant link pipe", "coolant_link", "Joins the strut line to the tip cooling line.", "Bolts between two flat joints.", "One smooth bend that goes in from behind.", [("two sharp elbows", "more pressure loss")], "Easy to bend.", dict(bore_mm=8, wall_mm=2), [P_], X, ["coolant_fixed_tube", "service_tube_2"])
    F("hub rear bulkhead", "hub_rear_bulkhead", "Closes the hub and anchors the centre tube.", "Bolts to a ledge in the hub skin; the bleed air behind the spike cannot pass it.", "Dished and ribbed, because a dish is stiffer than a flat plate.", [("seat on the sloping skin", "its rim would not pass through the rear flange")], ti, dict(outer_radius_mm=389, ribs=12), [P_, Q_], X, ["hub_skin"])
    F("centre tube", "centre_tube", "The rail on which the spike slides.", "Held by both hub bulkheads; without it nothing carries the spike.", "One wide tube is stiff and hides the drive inside.", [("three thin rails", "hard to keep in line when hot")], ni, dict(outer_radius_mm=R_CT, bore_radius_mm=R_CTI, length_mm=X_CT1 - X_CT0), [Q_, T_], X, ["hub_rear_bulkhead", "hub_front_bulkhead"])
    F("screw bearing housing", "screw_housing", "Holds the screw bearings.", "Sits inside the centre tube.", "A small part to machine exactly, instead of the long tube.", [("bearing seats cut in the tube", "deep inside and hard to machine")], ti, dict(bore_radius_mm=34.03), [Q_], X, ["centre_tube"])
    for k in (1, 2):
        b = "drive bearings"; F(f"screw bearing {k} outer ring", f"screw_bearing_outer_{k}", "Fixed track for the balls.", "Seated in the housing.", "Open on one side, so the balls go in straight.", [("closed track", "the balls could not be put in")], st, dict(outer_radius_mm=34, width_mm=14), [Q_, "speed"], X, ["screw_housing"]); F(f"screw bearing {k} balls", f"screw_bearing_balls_{k}", "Rolls between the two rings.", "Runs between the two tracks.", "Two rows share the push of the spike.", [("plain sleeve", "too much friction under heavy push")], "Ceramic balls run well with little grease.", dict(ball_diameter_mm=9.2, count=12), [Q_, "speed"], X, [f"screw_bearing_outer_{k}"]); F(f"screw bearing {k} inner ring", f"screw_bearing_inner_{k}", "Track that turns with the screw.", "Sits on the drive screw.", "Goes in after the balls.", [("track cut into the screw", "wear would scrap the whole screw")], st, dict(bore_radius_mm=12.03), [Q_, "speed"], X, [f"screw_bearing_balls_{k}"])
    F("bearing clamp", "screw_bearing_clamp", "Keeps the bearings in place.", "Pressed against the outer ring.", "Added last, so everything behind it can go in.", [("fixed lip", "would block the bearings")], "Strong fastener steel.", dict(thickness_mm=3), [Q_], X, ["screw_housing"])
    F("drive screw", "drive_screw", "Moves the spike when it turns.", "Turns in the two bearings and drives the nut.", "A screw holds its position when power is lost, if the motor brake is on.", [("gas piston", "less exact and needs seals")], st, dict(diameter_mm=28, pitch_mm=24, travel_mm=TRAVEL), [Q_, "speed"], B, ["screw_bearing_inner_1"])
    F("motor rotor", "motor_rotor", "Turning half of the spike motor.", "Fixed on the end of the screw.", "Sits right on the screw, so no gears are needed.", [("gearbox beside the tube", "no room and more parts")], "Shown in graphite colour; magnets are set in it.", dict(outer_radius_mm=25, air_gap_mm=.6), ["speed"], X, ["drive_screw"])
    F("motor stator", "motor_stator", "Fixed half of the spike motor.", "Fits in the rear of the centre tube.", "Eighteen slots for the coils.", [("motor outside the cowl", "needs a long shaft through a strut")], "Copper carries the current.", dict(slots=18), [T_], X, ["centre_tube"])
    F("motor cover", "motor_cover", "Closes the motor and carries its plug.", "Bolts to the rear end of the centre tube.", "Can be taken off without moving the spike.", [("welded cap", "the motor could not be serviced")], "Light and easy to machine.", dict(bolts=12), [], X, ["centre_tube"])
    F("drive nut", "ball_nut", "Turns the spin of the screw into a push.", "Runs on the screw and bolts to the drive tube.", "The side tube returns the balls to the start.", [("plain nut", "more friction and wear")], st, dict(length_mm=72), [Q_, "speed"], B, ["drive_screw"])
    F("drive tube", "push_tube", "Carries the push forwards to the cone.", "Joins the nut to the pull frame.", "Hollow, so the screw can pass inside it.", [("solid rod", "the screw would need another place")], ti, dict(outer_radius_mm=30, wall_mm=5), [Q_], B, ["ball_nut"])
    F("drive tube guide", "drive_gland", "Keeps the drive tube in the middle.", "Fits the front of the centre tube.", "A plain ceramic ring: the motion is slow.", [("ball bearing", "needless for slow sliding")], "Bronze slides well on metal.", dict(bore_radius_mm=30.05), [Q_], B, ["centre_tube"])
    F("position sensor", "position_sensor", "Measures where the spike is.", "Fixed to the front spider.", "A rod moving in a tube: no contact to wear.", [("counting motor turns only", "one missed turn would stay unnoticed")], "Rust-proof.", dict(bore_radius_mm=4.4), [T_], B, ["hub_front_bulkhead"])
    r = "spike rear section"
    F("spike shoulder", "spike_shoulder", "Widest part of the spike, with the bleed slots.", "Carries the rear bulkhead and the sleeve; it sets the narrowest gap for the air.", "A smooth curve from the cone to the hub; two rows of slanted slots take away the slow air at the wall.", [("no bleed", "the slow layer could break away and choke the inlet"), ("slots in the fixed hub", "no room beside the sliding sleeve")], ni, dict(shoulder_radius_mm=R_SH, slots=96, skin_mm=2.6, throat_area_m2=flow_area(1300.)), [P_, T_], B, [], r)
    F("rear spike bulkhead", "spike_aft_bulkhead", "Carries the rear slide bearing.", "Fits inside the shoulder and closes the cone against bleed air.", "Cone-shaped wall with ribs to carry side loads.", [("flat plate", "it would flex")], ti, dict(ribs=12), [P_, Q_], X, ["spike_shoulder"], r)
    F("rear slide bearing", "rear_bush", "Lets the spike slide on the tube.", "Pressed into the rear bulkhead.", "Grooves collect dust.", [("bronze sleeve", "too soft in bleed air near 1,250 K")], "Bronze slides well on nickel alloy.", dict(bore_radius_mm=R_CT + .05, grooves=12), [Q_], X, ["spike_aft_bulkhead"], r)
    F("position rod", "position_rod", "Moves with the spike inside the sensor.", "Screwed to the rear bulkhead.", "Slim rod with a gap all round.", [("cable and drum", "stretches")], "Polished hard steel.", dict(diameter_mm=8), [], X, ["spike_aft_bulkhead"], r)
    F("sliding sleeve", "spike_sleeve", "Keeps the outer wall closed when the spike moves.", "Fixed in the shoulder and slides in the hub seal.", "Longer than the travel, so the seal always has something to run on.", [("bellows", "would fold into the bleed air path")], "Stainless steel can be polished for the seal.", dict(outer_radius_mm=R_SL, wall_mm=R_SL - R_SLI, travel_mm=TRAVEL), [P_, "speed"], X, ["spike_shoulder"], r)
    F("coolant tube clip", "coolant_clip", "Stops the coolant tube from shaking.", "Clamped round the centre tube.", "Placed where no moving bearing passes.", [("clip near the front", "the front bearing slides there")], "Light and simple.", dict(width_mm=14), [Q_], B, ["centre_tube", "coolant_fixed_tube"])
    F("spike ring frame", "spike_frame_3", "Keeps the rear of the cone round.", "Sits under the joint between two cone sections.", "Open in the middle for the tube and pipe.", [("full bulkhead", "heavier with no use here")], ti, dict(holes=24), [Q_], B, ["spike_shoulder"])
    F("rear cone section", "spike_cone_3", "Cone skin near the lip.", "Rests on frames at both ends with a thin gap for growth.", "Separate sections can grow when hot without buckling.", [("one long cone", "it would warp between hot tip and cool rear")], ni, dict(joint_gap_mm=SLIT, skin_mm=2.6), [P_, T_], B, ["spike_frame_3"])
    F("front bearing frame", "spike_frame_2", "Carries the front slide bearing.", "Fits under the joint of two cone sections.", "Twelve ribs and holes save weight.", [("solid disc", "heavier")], ti, dict(ribs=12), [Q_], B, ["spike_cone_3"], "front bearing")
    F("front slide bearing", "front_bush", "Lets the spike slide on the tube.", "Fits in its frame from behind.", "Placed far from the rear bearing, so the spike cannot tilt.", [("one long bearing", "jams more easily")], "Bronze slides well on nickel alloy.", dict(bore_radius_mm=R_CT + .05), [Q_], X, ["spike_frame_2"], "front bearing")
    F("middle cone section", "spike_cone_2", "Cone skin in the hotter middle.", "Rests on two frames.", "Triangular ribs inside a thin skin.", [("honeycomb panel", "its glue would not stand the heat")], ni, dict(joint_gap_mm=SLIT, skin_mm=2.6), [P_, T_], B, ["spike_frame_2"])
    F("pull frame", "spike_frame_1", "Passes the drive force into the cone.", "Clamped on the end of the drive tube.", "Cone-shaped wall turns the push into the skin.", [("flat disc", "bends under the push")], ti, dict(bore_radius_mm=22.03), [Q_], B, ["push_tube", "spike_cone_2"])
    F("drive lock nut", "drive_locknut", "Locks the pull frame on the drive tube.", "Threads on the front of the drive tube.", "One large nut, reached before the front cone goes on.", [("weld", "the spike could not be taken off")], "Strong fastener steel.", dict(bore_radius_mm=22.03), [Q_], B, ["spike_frame_1"])
    F("sliding coolant tube", "coolant_slide_tube", "Takes helium to the tip while the spike moves.", "Slides inside the fixed tube.", "Curves gently from the side to the centre.", [("straight tube in the centre", "the drive is there")], "Easy to bend.", dict(bore_mm=10, wall_mm=2), [P_, T_], B, ["spike_frame_1"])
    F("front cone section", "spike_cone_1", "Cone skin just behind the tip.", "Joins the tip holder to the pull frame.", "Small ribs, because the cone is narrow here.", [("same alloy as the rear", "it runs hotter here")], "Niobium keeps its strength at very high heat; it needs a coating in air.", dict(joint_gap_mm=SLIT, skin_mm=2.6), [P_, T_], B, ["spike_frame_1"])
    F("tip holder", "tip_holder", "Joins the ceramic tip to the metal cone.", "Fits in the front cone and inside the tip.", "Small holes let the used helium leave.", [("glue only", "fails when hot")], "Niobium stands the heat beside the tip.", dict(vent_holes=12), [T_, Q_], B, ["spike_cone_1"])
    F("tip cooling jet", "tip_cooling_jet", "Sprays helium onto the inside of the tip.", "Fits in the holder.", "Small holes aim cold gas where the heat is greatest.", [("uncooled tip", "it would wear away sooner")], "Copper alloy spreads heat.", dict(holes=18, hole_mm=2.2), [P_, T_], B, ["tip_holder"])
    F("spike tip", "spike_tip", "Starts the shock wave.", "Screws on the holder; it can be replaced.", "Sharp, because a blunt nose makes a stronger shock and more loss.", [("blunt metal tip", "more loss, and it would soften")], "Ceramic composite stands more heat than metal.", dict(half_angle_deg=L.CONE_HALF, wall_mm=6), [P_, T_], B, ["tip_holder"])
    F("cowl middle hoop", "cowl_frame_3", "Joins front and rear cowl skins.", "Sits over the joint.", "Also the mounting for the door drives.", [("two hoops", "heavier")], ti, dict(wall_mm=2.6), [Q_], B, ["cowl_inner_aft"])
    F("door drive", "door_drive_\\d", "Moves one bleed door.", "Bolts to the middle hoop.", "One helium piston for each door, so one failure does not stop the others.", [("electric motor", "the air around it is too hot"), ("one ring moving all doors", "one jam would stop all six")], "Light housing.", dict(count=6), [T_, Q_], B, ["cowl_frame_3"])
    F("door rod", "door_rod_\\d", "Pushes the door.", "Pin at one end, drive at the other.", "Short and straight.", [("bent lever", "flexes")], "Rust-proof.", dict(diameter_mm=8), [Q_], B, ["door_drive_1"])
    q = "front inner skin"
    F("front inner cowl skin", "cowl_inner_front", "Outer wall of the narrowest passage.", "Joins the lip ring to the middle hoop.", "Straight here, because the spike does the narrowing.", [("moving cowl wall", "many hot moving parts")], ni, dict(wall_mm=SK, bore_radius_mm=L.R_LIP), [P_, T_], B, [], q)
    F("bleed door", "bleed_door_\\d", "Lets out air the engine cannot swallow.", "Hangs on open hinges in the front skin and is held shut by its rod.", "Six small doors just behind the narrowest point.", [("one large door", "uneven air around the engine")], ni, dict(count=6, length_mm=59), [P_, T_], OUTW, ["cowl_inner_front"], q)
    F("cowl front hoop", "cowl_frame_2", "Keeps the front of the cowl round.", "Bridges the two skins.", "Channel shape with holes.", [("solid ring", "heavier")], ti, dict(wall_mm=2.6), [Q_], B, ["cowl_inner_front"])
    F("lip ring", "cowl_frame_1", "Carries the six lip segments.", "Its tongue fits in the hollow of the lip.", "One full ring keeps the edge truly round.", [("lip bolted to the skins", "the edge would wander with heat")], ti, dict(wall_mm=3), [T_, Q_], B, ["cowl_inner_front"])
    F("lip segment", "cowl_lip_\\d", "Splits the captured air from the rest.", "Slides on the tongue of the lip ring.", "Six segments with thin gaps can grow when hot, and one can be changed alone.", [("one full ring", "it would crack or buckle when the edge is hot")], "Niobium stands the heat at the thin edge; it needs a coating in air.", dict(count=6, edge_mm=.25, lip_radius_mm=L.R_LIP), [P_, T_], B, ["cowl_frame_1"])
    F("cowl joint rail", "cowl_rail_\\d", "Backs the seam between two panels.", "Lies in notches of the hoops.", "T-shape gives both panel edges a seat.", [("overlapping panels", "leave a step in the air")], ti, dict(count=6), [Q_], OUTW, ["cowl_frame_2"])
    F("front outer panel", "cowl_panel_front_\\d", "Smooth outer skin behind the lip.", "Screwed to hoops and rails.", "Six panels come off for access.", [("one-piece skin", "no access to doors and drives")], ti, dict(wall_mm=SK, count=6), [P_, T_], OUTW, ["cowl_frame_2", "cowl_frame_3"])
    b = "rear outer panel"
    F("rear outer panel", "cowl_panel_rear_\\d", "Outer skin with louvre openings.", "Screwed to hoops and rails.", "All six are the same part.", [("different panel at each place", "more kinds of part")], ti, dict(wall_mm=SK, count=6), [P_, T_], OUTW, ["cowl_frame_4", "cowl_frame_5"], b)
    F("spill louvre", "louvre_\\d+", "Lets the spare air leave along the cowl.", "Fits into a panel opening from inside.", "Slanted slats turn the air rearwards.", [("open holes", "the air would leave sideways and cause drag")], "Stands warm air.", dict(count=12, slats=6), [P_, T_], INW, ["cowl_panel_rear_1"], b)
    F("cowl joint strap", "cowl_strap_\\d", "Covers the seam between front and rear panels.", "Screwed over the panel edges between two fairings.", "Two rows of screws hold both panels with one part.", [("bare butt joint", "leaks, and the edges can lift")], "", dict(width_mm=24, screws=34, count=6), [T_], OUTW, ["cowl_panel_front_1", "cowl_panel_rear_1"])
    F("bleed outlet fairing", "fairing_\\d", "Covers the bleed pipe and turns its air rearwards.", "Sits on front and rear panels.", "Long teardrop shape with an open rear end.", [("bare pipe end", "more drag, and the air would blow outwards")], ti, dict(wall_mm=2, count=6), [P_], OUTW, ["cowl_panel_front_1", "cowl_panel_rear_1"])
    F("air sensor rake", "sensor_rake_\\d", "Measures air pressure at five heights.", "Bolts to a pad on the rear skin.", "Comes out through its own slot for cleaning.", [("holes in the wall only", "they do not see the middle of the stream")], "Rust-proof.", dict(count=3, probes=5), [P_, T_], OUTW, ["cowl_inner_aft"])
    F("pressure pipe", "pressure_pipe_\\d", "Links a rake to the sensors.", "Clipped to the rear panels.", "Three arcs, so each can be lifted off.", [("full ring", "could not pass over the fairings")], "Easy to bend.", dict(count=3, outer_radius_mm=3.2), [P_], OUTW, ["sensor_rake_1"])
    F("cowl cable bundle", "harness_\\d", "Signals of the cowl sensors.", "Clipped behind the panels' edge.", "Three arcs with plugs between them.", [("full ring", "could not pass over the fairings")], "Silicone stands warmth and stays flexible.", dict(count=3, outer_radius_mm=4.2), [T_], OUTW, ["cowl_panel_rear_1"])
    for w in out.values(): w["material_why"] = MATWHY[next(m for i, m in mats.items() if re.search(w["match"], i))]
    return out
