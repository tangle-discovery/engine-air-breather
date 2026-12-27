"""Geometry library on manifold3d: everything returned is a closed solid. All primitives are built along +X (see common.py for the angle convention).
Rules that keep mating faces exact: mate on flat planes, or give both round faces the SAME n (n is always a multiple of 12 with a common phase)."""
import numpy as np, manifold3d as m3
from manifold3d import Manifold, CrossSection, Mesh
CYC = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], float)          # (a,b,c) -> (c,a,b): lathe/extrude axis Z -> X
D2R = np.pi / 180

class Proto:
    """A shape shared by identical parts. solid = full detail (checks, renders). light = optional coarser twin used only in the GLB.
    heat = optional f(points Nx3 in PROTO coordinates) -> temperature in kelvin; the renderer and GLB turn it into heat-tint colour.
    finish = optional surface hint for the renderer: 'machined','brushed','cast','printed','polished','blasted','coated','lathe' ('' = the material's default)."""
    def __init__(s, solid, light=None, heat=None, finish="", key=None): s.solid, s.light, s.heat, s.finish, s.key = solid, light, heat, finish, key

def seg(r): return 8 if r < 1.5 else 12 if r < 4 else 24 if r < 14 else 36 if r < 34 else 48 if r < 80 else 72 if r < 180 else 96 if r < 300 else 144
def _ck(m, what):
    if m.status() != m3.Error.NoError or m.is_empty() or m.volume() <= 0: raise ValueError(f"bad solid from {what}: {m.status()} vol={m.volume()}")
    return m
# ---------- lathe, extrude
def rev(profile, n=None, deg=360.0, t0=0.0):
    """Lathe an (x, r) polygon about X. deg<360 gives a sector starting at angle t0."""
    P = np.asarray(profile, float); n = n or seg(P[:, 1].max()); cs = CrossSection([P[:, ::-1]], m3.FillRule.NonZero) if hasattr(m3, "FillRule") else CrossSection([P[:, ::-1] if _area(P[:, ::-1]) > 0 else P[::-1, ::-1]])
    m = Manifold.revolve(cs, int(n), float(deg)).transform(CYC); return _ck(rotx(m, t0) if t0 else m, "rev")
def _area(p): return .5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
def cyl(r, x0, x1, n=None, r1=None): return cone(r, r if r1 is None else r1, x0, x1, n)
def cone(ra, rb, x0, x1, n=None): return rev([(x0, 0), (x1, 0), (x1, rb), (x0, ra)] if min(ra, rb) > 0 else ([(x0, 0), (x1, 0), (x0, ra)] if rb <= 0 else [(x0, 0), (x1, 0), (x1, rb)]), n or seg(max(ra, rb)))
def tube(ro, ri, x0, x1, n=None): return rev([(x0, ri), (x1, ri), (x1, ro), (x0, ro)], n or seg(ro))
def rod(r, x0, x1, c=0.6, n=None): return rev([(x0, 0), (x1, 0), (x1, r - c), (x1 - c, r), (x0 + c, r), (x0, r - c)], n or seg(r))      # chamfered ends
def prism(poly_yz, x0, x1, twist=0.0, ndiv=0, scale=(1, 1)):
    """Extrude a (y, z) polygon from x0 to x1. poly may be a list of polygons (outer counter-clockwise, holes clockwise) or a CrossSection."""
    if isinstance(poly_yz, CrossSection): cs = poly_yz
    else:
        L = [np.asarray(p, float) for p in (poly_yz if np.ndim(poly_yz[0][0]) else [poly_yz])]
        if len(L) == 1 and _area(L[0]) < 0: L = [L[0][::-1]]
        cs = CrossSection(L)
    return _ck(Manifold.extrude(cs, float(x1 - x0), int(ndiv), float(twist), scale).transform(CYC).translate((x0, 0, 0)), "prism")
def box(lo, hi): lo, hi = np.array(lo, float), np.array(hi, float); return Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
def cbox(lo, hi, c=1.0):
    """Box with every edge chamfered by c (use it instead of box for anything visible)."""
    lo, hi = np.array(lo, float), np.array(hi, float); P = []
    for sx in (0, 1):
        for sy in (0, 1):
            for sz in (0, 1):
                q = np.array([lo[0] if not sx else hi[0], lo[1] if not sy else hi[1], lo[2] if not sz else hi[2]]); d = np.array([1 - 2 * sx, 1 - 2 * sy, 1 - 2 * sz]) * c
                for k in range(3): v = q + d; v[k] = q[k]; P.append(v)
    return hull(np.array(P))
def hull(points_or_manifolds):
    return _ck(Manifold.hull_points(np.asarray(points_or_manifolds, float)) if isinstance(points_or_manifolds, np.ndarray) else Manifold.batch_hull(list(points_or_manifolds)), "hull")
def sphere(r, n=None, c=(0, 0, 0)): return Manifold.sphere(float(r), int(n or seg(r))).translate(tuple(map(float, c)))
def ngon(r, n, phase=0.0): a = (np.arange(n) / n * 360 + phase) * D2R; return np.stack([r * np.cos(a), r * np.sin(a)], 1)
def rrect(w, h, r, k=4): """Rounded rectangle (y,z) polygon centred on 0."""; r = min(r, w / 2 - 1e-3, h / 2 - 1e-3); return np.array([(sx * (w / 2 - r) + r * np.cos(a), sy * (h / 2 - r) + r * np.sin(a)) for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for a in (a0 + np.arange(k + 1) * 90 / k) * D2R])
# ---------- booleans
def U(*ms): ms = _flat(ms); return ms[0] if len(ms) == 1 else Manifold.batch_boolean(ms, m3.OpType.Add)
def cut(a, *bs): bs = _flat(bs); return a if not bs else a - U(*bs)
def both(a, b): return a ^ b
def _flat(x): r = []; [r.extend(_flat(i)) if isinstance(i, (list, tuple)) else r.append(i) for i in x]; return r
def biggest(m): return max(m.decompose(), key=lambda q: q.volume())          # drop slivers left by a cut (check that nothing real is lost)
# ---------- placement
def eye(): return np.eye(4)
def shift(x=0, y=0, z=0): M = np.eye(4); M[:3, 3] = (x, y, z); return M
def rx(t): c, s = np.cos(t * D2R), np.sin(t * D2R); M = np.eye(4); M[1:3, 1:3] = [[c, -s], [s, c]]; return M          # turns about the engine axis
def aim(p, d, up=None):
    """4x4 that puts a thing built along +X at point p, pointing along d."""
    d = np.array(d, float); d /= np.linalg.norm(d); u = np.array(up if up is not None else ((0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)), float); y = np.cross(u, d); y /= np.linalg.norm(y); M = np.eye(4); M[:3, 0] = d; M[:3, 1] = y; M[:3, 2] = np.cross(d, y); M[:3, 3] = p; return M
def put(m, M): return m.transform(np.asarray(M)[:3, :4])
def move(m, x=0, y=0, z=0): return m.translate((float(x), float(y), float(z)))
def rotx(m, t): return put(m, rx(t))
def ring(m, n, t0=0.0, skip=()): return [rotx(m, t0 + 360.0 * k / n) for k in range(n) if k not in skip]          # n copies about X
def pol(x, r, t): return np.array([x, r * np.cos(t * D2R), r * np.sin(t * D2R)])          # engine cylindrical -> xyz
def er(t): return np.array([0, np.cos(t * D2R), np.sin(t * D2R)])                         # outward unit vector
def et(t): return np.array([0, -np.sin(t * D2R), np.cos(t * D2R)])                        # unit vector towards growing t
# ---------- paths and tubes
def fillet(P, R, step=8.0):
    """Round the corners of a polyline to bend radius R (reduced where legs are short). step = degrees per facet."""
    P = [np.array(p, float) for p in P]; out = [P[0]]
    for a, b, c in zip(P[:-2], P[1:-1], P[2:]):
        u = (a - b); v = (c - b); lu, lv = np.linalg.norm(u), np.linalg.norm(v); u /= lu; v /= lv; ang = np.arccos(np.clip(u @ v, -1, 1)); turn = np.pi - ang
        if turn < 1e-3: continue
        d = min(R * np.tan(turn / 2), lu * (.98 if a is P[0] else .49), lv * (.98 if c is P[-1] else .49)); r = d / np.tan(turn / 2); w = (u + v) / np.linalg.norm(u + v); ctr = b + w * r / np.cos(turn / 2)
        e1 = b + u * d - ctr; e1 /= np.linalg.norm(e1); e2 = -u; k = max(2, int(np.ceil(np.degrees(turn) / step)))
        out += [ctr + r * (np.cos(q) * e1 + np.sin(q) * e2) for q in np.linspace(0, turn, k + 1)]
    out.append(P[-1]); q = [out[0]]; [q.append(p) for p in out[1:] if np.linalg.norm(p - q[-1]) > 1e-4]; return np.array(q)
def hug(x0, r0, t0, x1, r1, t1, step=5.0):
    """Points of a smooth path that wraps round the engine from (x0,r0,t0) to (x1,r1,t1)."""
    k = max(2, int(abs(t1 - t0) / step) + 1); s = np.linspace(0, 1, k + 1); e = s * s * (3 - 2 * s); return [pol(x0 + (x1 - x0) * b, r0 + (r1 - r0) * b, t0 + (t1 - t0) * a) for a, b in zip(s, e)]
def smooth(P, step=6.0):
    """Centripetal Catmull-Rom spline through waypoints: flowing pipes and cables. Straight lead-in: give two points on the port axis."""
    P = np.array(P, float); P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = [P[1]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1:i + 3]; t = np.r_[0, np.cumsum([max(np.linalg.norm(b - a), 1e-6) ** .5 for a, b in ((p0, p1), (p1, p2), (p2, p3))])]; k = max(2, int(np.ceil(np.linalg.norm(p2 - p1) / step)))
        for u in np.linspace(t[1], t[2], k + 1)[1:]:
            L = lambda a, b, ta, tb: a * (tb - u) / (tb - ta) + b * (u - ta) / (tb - ta); A1, A2, A3 = L(p0, p1, t[0], t[1]), L(p1, p2, t[1], t[2]), L(p2, p3, t[2], t[3]); out.append(L(L(A1, A2, t[0], t[2]), L(A2, A3, t[1], t[3]), t[1], t[2]))
    return np.array(out)
def frames(P, closed=False):
    """Twist-free frames along a path: returns tangents, normals, binormals."""
    P = np.asarray(P, float); d = np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    T = (d + np.roll(d, 1, 0)) if closed else np.vstack([d[0], d[1:] + d[:-1], d[-1]]); T /= np.linalg.norm(T, axis=1)[:, None]
    a = np.eye(3)[np.argmin(np.abs(T[0]))]; n = np.cross(T[0], a); n /= np.linalg.norm(n); N = [n]
    for i in range(1, len(P)):
        v = P[i] - P[i - 1]; c = v @ v; r = N[-1] - 2 / c * (v @ N[-1]) * v; tl = T[i - 1] - 2 / c * (v @ T[i - 1]) * v; w = T[i] - tl; c2 = w @ w; r = r - (2 / c2 * (w @ r) * w if c2 > 1e-18 else 0); r -= (r @ T[i]) * T[i]; N.append(r / np.linalg.norm(r))
    N = np.array(N); return T, N, np.cross(T, N)
def mesh(v, f): return Manifold(Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)))
def skin(rings, closed=False, inner=None):
    """Closed solid through matching rings (k x n x 3, counter-clockwise seen from the end looking back). inner = matching rings of a bore (makes a duct). Ends are capped; caps are fans, so end rings must be star-shaped."""
    A = np.asarray(rings, float); k, n = A.shape[:2]; j = np.arange(n); j1 = (j + 1) % n; F = []; kk = k if closed else k - 1
    def side(o, flip):
        for i in range(kk):
            a, b = o + i * n, o + ((i + 1) % k) * n; q = [np.stack([a + j, a + j1, b + j1], 1), np.stack([a + j, b + j1, b + j], 1)]; F.extend([t[:, ::-1] if flip else t for t in q])
    side(0, False); V = [A.reshape(-1, 3)]; m = (k - 1) * n
    if inner is not None:
        B = np.asarray(inner, float); V.append(B.reshape(-1, 3)); o = k * n; side(o, True)
        if not closed:
            for a, b, fl in ((0, o, True), (m, o + m, False)): q = [np.stack([a + j, a + j1, b + j1], 1), np.stack([a + j, b + j1, b + j], 1)]; F.extend([t[:, ::-1] if fl else t for t in q])
    elif not closed:
        V.append(np.array([A[0].mean(0), A[-1].mean(0)])); o = k * n; F += [np.stack([np.full(n, o), j1, j], 1), np.stack([np.full(n, o + 1), m + j, m + j1], 1)]
    s = mesh(np.concatenate(V), np.concatenate(F)); return _ck(s if s.volume() > 0 or s.is_empty() else mesh(np.concatenate(V), np.concatenate(F)[:, ::-1]), "skin")
def sweep(P, ro, ri=0.0, n=None, closed=False):
    """Round tube (or rod if ri=0) along a path. ro, ri may be arrays (one per point). Keep every bend radius above ro."""
    P = np.asarray(P, float); T, N, B = frames(P, closed); n = n or max(8, seg(np.max(ro))); a = np.arange(n) * 2 * np.pi / n
    if closed:                                              # spread the closing twist evenly
        ph = np.arctan2(N[0] @ B[-1], N[0] @ N[-1]); w = np.linspace(0, ph, len(P)); N, B = N * np.cos(w)[:, None] + B * np.sin(w)[:, None], B * np.cos(w)[:, None] - N * np.sin(w)[:, None]
    C = np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None]; R = lambda r: P[:, None] + C * np.broadcast_to(np.asarray(r, float), (len(P),))[:, None, None]
    return skin(R(ro), closed, R(ri) if np.max(ri) > 0 else None)
def torus(R, r, x=0.0, ri=0.0, n=None, k=None):
    """Ring pipe about the engine axis; ri>0 makes it hollow."""
    a = np.arange(k or seg(R)) * 2 * np.pi / (k or seg(R)); return sweep(np.stack([np.full(len(a), x), R * np.cos(a), R * np.sin(a)], 1), r, ri, n, True)
def helix(R, pitch, turns, r, x0=0.0, n=None, per=36, R1=None): s = np.linspace(0, turns, int(per * turns) + 1); q = R + ((R1 or R) - R) * s / turns; return sweep(np.stack([x0 + pitch * s, q * np.cos(2 * np.pi * s), q * np.sin(2 * np.pi * s)], 1), r, 0, n or 8)
# ---------- ready-made details (all along +X from x=0)
def bolt(d, L, head="flange", washer=True):
    """Headed bolt: seat plane at x=0, shank goes to -L, head sits on +x. head: 'flange' (12-point), 'hex', 'cap' (socket)."""
    r = d / 2; n = max(12, seg(r)); w = 0.18 * d if washer else 0; h = 0.95 * d; parts = [rev([(-L, 0), (.01, 0), (.01, r), (-L + .15 * d, r), (-L, r * .8)], n)]
    if w: parts.append(tube(1.05 * d, r * .5, 0, w, 24))
    if head == "flange": c12 = CrossSection([ngon(.78 * d, 6)]) + CrossSection([ngon(.78 * d, 6, 30)]); parts += [cone(1.02 * d, .86 * d, w, w + .3 * d, 24), cut(prism(c12, w + .1 * d, w + h), cyl(.3 * d, w + h - .25 * d, w + h + 1, 12))]
    elif head == "hex": parts.append(both(prism(ngon(.92 * d, 6), w, w + .7 * d), rev([(w, 0), (w + .7 * d, 0), (w + .7 * d, .8 * d), (w + .55 * d, .93 * d), (w, .93 * d)], 24)))
    else: parts.append(cut(rev([(w, 0), (w + d, 0), (w + d, .7 * d), (w + .9 * d, .78 * d), (w, .78 * d)], 24), prism(ngon(.42 * d, 6), w + .5 * d, w + d + 1)))
    return U(parts)
def nut(d): """Self-locking nut on x=0..0.9d, bore d."""; return cut(U(both(prism(ngon(.92 * d, 6), 0, .7 * d), rev([(0, 0), (.7 * d, 0), (.7 * d, .82 * d), (.6 * d, .93 * d), (0, .93 * d)], 24)), rev([(.6 * d, 0), (.95 * d, 0), (.95 * d, .6 * d), (.6 * d, .72 * d)], 24)), cyl(d / 2, -1, d, max(12, seg(d / 2))))
def flange(ri, ro, t, bc=None, nb=0, hole=None, x=0.0, hub=0.0, hubr=None, t0=0.0, scallop=0.0):
    """Flat ring x..x+t with bolt holes, optional welding hub towards +x, optional scalloped rim (lightened between bolts)."""
    n = seg(ro); c = min(1.0, t / 5); p = [(x, ri), (x + t + hub, ri)] + ([(x + t + hub, hubr), (x + t, (hubr or ri) + .35 * hub)] if hub else []) + [(x + t, ro - c), (x + t - c, ro), (x + c, ro), (x, ro - c)]; m = rev(p, n)
    if nb:
        cs = [put(cyl(hole / 2, x - 1, x + t + 1 + 0, max(12, seg(hole / 2))), rx(t0 + 360 * k / nb) @ shift(0, bc)) for k in range(nb)]
        if scallop: cs += [put(cyl(scallop, x - 1, x + t + .001, 24), rx(t0 + 360 * (k + .5) / nb) @ shift(0, ro + scallop * .45)) for k in range(nb)]
        m = cut(m, cs)
    return m
def bolts_at(x, bc, nb, t0=0.0, flip=False, y=0.0, z=0.0, base=None):
    """4x4 placements for bolts on a flange face at x (heads towards +x, or -x if flip)."""
    F = np.eye(4) if not flip else np.diag([-1., 1, -1, 1]); B = np.eye(4) if base is None else np.asarray(base); return [B @ shift(x, y, z) @ rx(t0 + 360 * k / nb) @ shift(0, bc) @ F for k in range(nb)]
def bellows(ri, x0, x1, nconv, amp, wall=0.8, n=None):
    """Thin convoluted flexible section, inner radius ri, outer about ri+amp."""
    s = np.linspace(0, nconv, nconv * 8 + 1); r = ri + amp * .5 * (1 - np.cos(2 * np.pi * s)); x = x0 + (x1 - x0) * s / nconv; P = np.stack([x, r], 1); d = np.gradient(P, axis=0); nn = np.stack([-d[:, 1], d[:, 0]], 1); nn /= np.linalg.norm(nn, axis=1)[:, None]; O = P + nn * wall; O[0, 0] = x0; O[-1, 0] = x1; return rev(np.vstack([P, O[::-1]]), n or seg(ri + amp))
def weld(r, x=0.0, w=2.0, h=0.7, n=None): """Raised rippled weld bead around radius r (union it into the part it belongs to)."""; a = np.linspace(0, np.pi, 6); return rev([(x - w, r - .4)] + [(x - w * np.cos(q), r + h * np.sin(q)) for q in a] + [(x + w, r - .4)], n or seg(r))
def vclamp(r, x=0.0, w=16.0, h=9.0): """V-band clamp around radius r: band, tee-bolt and trunnions in one solid."""; b = rev([(x - w / 2, r), (x + w / 2, r), (x + w / 2, r + h * .45), (x + w * .28, r + h), (x - w * .28, r + h), (x - w / 2, r + h * .45)]); g = [move(cyl(h * .55, -w * .6, w * .6, 24), x, r + h * .9, s * h * 1.7) for s in (-1, 1)]; return U(b, g, put(rod(h * .28, -h * 3, h * 3.6), aim((x, r + h * .9, 0), (0, 0, 1))))
def airfoil(chord, thick, camber=0.1, n=14):
    """Closed blade section in (x, t) with x from 0 to chord."""
    s = .5 * (1 - np.cos(np.linspace(0, np.pi, n))); yt = 5 * thick * (.2969 * np.sqrt(s) - .126 * s - .3516 * s ** 2 + .2843 * s ** 3 - .1036 * s ** 4); yc = 4 * camber * s * (1 - s); up = np.stack([s, yc + yt], 1); lo = np.stack([s, yc - yt], 1)[1:-1][::-1]; return np.vstack([up, lo]) * chord
def blade(r0, r1, chord0, chord1, stag0, stag1, thick=.09, camber=.1, k=5, n=12):
    """Twisted blade standing on +Y from radius r0 to r1; stagger in degrees from the engine axis; centred on x=0."""
    R = []
    for s in np.linspace(0, 1, k): c = chord0 + (chord1 - chord0) * s; a = (stag0 + (stag1 - stag0) * s) * D2R; q = airfoil(c, thick, camber, n) - [c / 2, 0]; r = r0 + (r1 - r0) * s; R.append(np.stack([q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), np.full(len(q), r), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)], 1))
    return skin(R)
def isogrid(R, x0, x1, pocket, depth, rib=3.0, n_t=48, out=True, skip=None):
    """List of triangular-pocket cutters for the outside (or inside) of a drum of radius R. Subtract them. skip(x,t)->bool leaves an area solid."""
    w = 2 * np.pi * R / n_t; h = w * .866; C = []; k = int((x1 - x0) // h)
    if k < 1: return C
    h = (x1 - x0) / k; rr = rib * .5 / .5
    for i in range(k):
        for j in range(2 * n_t):
            t = (j + (i % 2)) * 180.0 / n_t; xc = x0 + h * (i + (.36 if j % 2 else .64)); s = 1 if j % 2 else -1
            if skip and skip(xc, t): continue
            q = 1 - 1.9 * rib / h; tri = np.array([(s * h * .64 * q, 0), (-s * h * .36 * q, w / 2 * q), (-s * h * .36 * q, -w / 2 * q)]) ; r0, r1 = (R - depth, R + depth) if out else (R - depth, R + depth)
            C.append(put(hull(np.vstack([np.stack([tri[:, 0], np.full(3, a), tri[:, 1]], 1) for a in (r0, r1)])), shift(xc) @ rx(t)))
    return C
