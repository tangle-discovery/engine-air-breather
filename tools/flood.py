"""python3 tools/flood.py [module ...]            whole engine or only the modules named (default: every module in out/_cache), rays along +X, step 0.8 mm
   python3 tools/flood.py --module cooler [--box x0 y0 z0 x1 y1 z1 | --part ID] [--step .22] [--probe name:fluid:x,y,z ...]     fine local test of one box
Does every fluid have an open path to all its ports, and does it stay away from the outside and from the other fluids?

How it works. Lines parallel to X run through the solid metal of every part on a STEP mm grid; where a line is in metal is exact. What is left is empty. A square of four neighbouring
lines counts as open only where all four are open together, and only over lengths above STEP, so hairline gaps between touching faceted parts do not read as leaks. Empty stretches of
neighbouring squares join when they overlap. Joined empty space = one region (union-find).
What it can see: openings wider than about 2 x STEP always, narrower than STEP never. Walls thinner than STEP that run along X may be missed (a false leak, never a hidden one).
So running clearances, seals and thread leakage are NOT tested: this is a connection test, not a leak-tightness test.
Where fluids are meant to meet or end, virtual plugs close the space (see plugs()). A port whose partner module is absent gets a virtual cap, so every module can be tested alone.
A failure is located by closing the open space step by step until the wrong path is cut: the place where it is cut is the hole."""
import os, sys, json, time, argparse, collections
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [p for p in (R + "/src", R + "/tools") if p not in sys.path]
import numpy as np
from floodcore import _raster, _union, _dilate, _empty, _label, _bfs, _cols, _join, _bvh, _shoot, walls, clearance
from concurrent.futures import ThreadPoolExecutor
UM = 1000.0; CLOSE = 100          # 0.1 mm: gaps in X up to this are contact between faces, not openings (touch limit of check.py is 0.08)

# ------------------------------------------------------------------ lines through metal
class Level:
    """Open space at one closing level n: a square of (n+1) x (n+1) lines must be clear and longer than n steps."""
    def __init__(s, G, n, metal):
        s.G, s.n, s.metal = G, n, metal; s.gap = int(n * G.h * UM); s.p, s.a, s.b = _empty(*metal, G.ny * G.nz, G.L, s.gap); s.lab = _label(s.p, s.a, s.b, G.ny, G.nz, s.gap)
    def up(s, o): G = s.G; return Level(G, s.n + o, _dilate(*s.metal, G.ny, G.nz, int((s.n + o) * G.h * UM), o))       # o <= n + 1
    def pos(s, i, x=None): i = np.asarray(i); c = np.searchsorted(s.p, i, "right") - 1; j, k = c // s.G.nz, c % s.G.nz; x = (s.a[i] + s.b[i]) / 2 if x is None else x; return np.stack([s.G.lo[0] + x / UM, s.G.y0 + (j + s.n / 2) * s.G.h, s.G.z0 + (k + s.n / 2) * s.G.h], -1)
    def locate(s, p, reach=2):
        G = s.G; j0 = (p[1] - G.y0) / G.h - s.n / 2; k0 = (p[2] - G.z0) / G.h - s.n / 2; x = (p[0] - G.lo[0]) * UM; best = None
        for j in range(int(j0) - reach, int(j0) + reach + 2):
            for k in range(int(k0) - reach, int(k0) + reach + 2):
                if not (0 <= j < G.ny and 0 <= k < G.nz): continue
                c = j * G.nz + k
                for r in range(s.p[c], s.p[c + 1]):
                    d = np.hypot(np.hypot(j - j0, k - k0) * G.h, max(0, s.a[r] - x, x - s.b[r]) / UM)
                    if d <= (reach + .5) * G.h * 1.42 and (best is None or d < best[0]): best = (d, r)
        return None if best is None else int(best[1])

class Grid:
    def __init__(s, items, h, lo=None, hi=None, frame=None, pad=4.0, workers=4):
        """items: [(id, V, F)] in engine coordinates. frame: optional 4x4; the test then runs in that frame (rays along its X). lo, hi: optional box (in that frame)."""
        T = None if frame is None else np.linalg.inv(np.asarray(frame, float)); s.frame = frame; s.h = h; IT = []; local = lo is not None
        for i, V, F in items:
            V = np.asarray(V, float); V = V if T is None else V @ T[:3, :3].T + T[:3, 3]; b0, b1 = V.min(0), V.max(0)
            if local and ((b0 > hi).any() or (b1 < lo).any()): continue
            IT.append((i, V, np.asarray(F, np.int64), b0, b1))
        if not local: lo = np.min([q[3] for q in IT], 0) - pad; hi = np.max([q[4] for q in IT], 0) + pad
        s.lo, s.hi = np.array(lo, float), np.array(hi, float); s.y0, s.z0 = s.lo[1] + .0123457, s.lo[2] + .0234571; s.ny, s.nz = int((s.hi[1] - s.y0) / h) + 1, int((s.hi[2] - s.z0) / h) + 1; s.L = int((s.hi[0] - s.lo[0]) * UM); n = s.ny * s.nz
        cnt = np.zeros(n, np.int32); e8 = np.zeros(1, np.int64); e4 = np.zeros(1, np.int32); W = np.linspace(0, s.ny, workers * 4 + 1).astype(int); off = s.lo[0]
        s.ids = [q[0] for q in IT]
        for q in range(len(IT)): i, V, F, b0, b1 = IT[q]; IT[q] = (i, V - [off, 0, 0], F, b0, b1)
        items.clear() if not local else None
        thin = set(); TH = {}                                       # thin-walled parts (bellows, fine tubes) get lines twice as close, so walls down to half a step hold
        for i, V, F, b0, b1 in IT:
            k = id(F)
            if k not in TH: A = V[F]; c = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); TH[k] = abs((A[:, 0] * c).sum()) / 6 * 2 / max(np.linalg.norm(c, axis=1).sum() / 2, 1e-9)
            if TH[k] < 2.8 * h: thin.add(i)
        s.thin = len(thin)
        def go(j0, j1, ptr, X, fill):
            for i, V, F, b0, b1 in IT:
                if b1[1] >= s.y0 + j0 * h and b0[1] <= s.y0 + (j1 + 1) * h:
                    for dy, dz in ((0, 0), (.5, 0), (0, .5), (.5, .5)) if i in thin else ((0, 0),): _raster(V, F, s.y0 + dy * h, s.z0 + dz * h, h, s.ny, s.nz, j0, j1, cnt, ptr, X, fill)
        with ThreadPoolExecutor(workers) as ex: list(ex.map(lambda w: go(w[0], w[1], e8, e4, False), zip(W[:-1], W[1:])))
        s.odd = int((cnt % 2 == 1).sum()); ptr = np.r_[0, np.cumsum(cnt, dtype=np.int64)]; X = np.empty(ptr[-1], np.int32); cnt[:] = 0
        with ThreadPoolExecutor(workers) as ex: list(ex.map(lambda w: go(w[0], w[1], ptr, X, True), zip(W[:-1], W[1:])))
        s.crossings = len(X); IT.clear(); s.metal = _union(ptr, X, n, s.L, CLOSE); del X, ptr, cnt
    def level1(s): return Level(s, 1, _dilate(*s.metal, s.ny, s.nz, int(s.h * UM)))
    def plug_ball(s, c, r):
        """Fill a ball with virtual metal (used after a hole is found, to look for the next one)."""
        p, lo, hi = s.metal; J = np.arange(max(0, int((c[1] - r - s.y0) / s.h)), min(s.ny, int((c[1] + r - s.y0) / s.h) + 2)); K = np.arange(max(0, int((c[2] - r - s.z0) / s.h)), min(s.nz, int((c[2] + r - s.z0) / s.h) + 2)); jj, kk = np.meshgrid(J, K, indexing="ij")
        d2 = (s.y0 + jj * s.h - c[1]) ** 2 + (s.z0 + kk * s.h - c[2]) ** 2; m = d2 < r * r; col = (jj * s.nz + kk)[m]; w = np.sqrt(r * r - d2[m])
        if not len(col): return
        x0 = np.clip((c[0] - w - s.lo[0]) * UM, 0, s.L).astype(np.int32); x1 = np.clip((c[0] + w - s.lo[0]) * UM, 0, s.L).astype(np.int32); o = np.argsort(col); col, x0, x1 = col[o], x0[o], x1[o]
        n = s.ny * s.nz; q = np.zeros(n + 1, np.int64); q[col + 1] = 1; q = np.cumsum(q)
        s.metal = _join(p, lo, hi, q, x0, x1, n)
# ------------------------------------------------------------------ where is it?
def near_parts(metas, pt, k=4, reach=25.0):
    """Names of the parts closest to a point (exact surface distance), nearest first."""
    import solids
    from manifold3d import Manifold
    o = []; q = Manifold.cube((.02, .02, .02), True).translate(tuple(map(float, pt)))
    for p in metas:
        b = np.array(p["bbox"]); d = np.linalg.norm(np.maximum(0, np.maximum(b[:3] - pt, pt - b[3:])))
        if d <= reach: o.append((d, p))
    o.sort(key=lambda t: t[0]); r = []
    for d, p in o:
        if len(r) >= k and d > sorted(r)[k - 1][0]: break
        g = p["_gap"](pt) if "_gap" in p else solids.solid(p).min_gap(q, reach)
        if g < reach: r.append((round(float(g), 2), p["id"]))
    return [f"{i} ({g} mm)" for g, i in sorted(r)[:k]]
def out_pt(G, p): p = np.asarray(p, float); p = p if G.frame is None else np.asarray(G.frame)[:3, :3] @ p + np.asarray(G.frame)[:3, 3]; return [round(float(c), 1) for c in p]
def cyl_text(p): return f"x={p[0]:.0f} r={np.hypot(p[1], p[2]):.0f} t={np.degrees(np.arctan2(p[2], p[1])) % 360:.0f} deg"
def find_hole(L1, s, e, metas, maxlev=16):
    """The narrowest place between two joined stretches: close the space step by step and see where the route is cut."""
    G = L1.G; col = _cols(L1.p, G.ny * G.nz); best = None
    for s in dict.fromkeys(np.atleast_1d(s).tolist()):              # of all probes of this fluid take the one nearest to the hole, so that its own narrow passages are not blamed
        pre = _bfs(L1.p, L1.a, L1.b, G.ny, G.nz, L1.gap, col, s, e, L1.lab, 0); q = [e]
        while q[-1] != s and pre[q[-1]] >= 0: q.append(pre[q[-1]])
        q = np.array(q[::-1]); del pre
        if e == 0: o = np.where((L1.a[q] <= 0) | (L1.b[q] >= G.L))[0]; q = q[:o[0] + 1] if len(o) else q        # stop where the route first sees open sky along X
        if best is None or len(q) < len(best): best = q
    q = best; e = q[-1]                                             # walk the chain with x moved as little as possible
    x = (L1.a[q[0]] + L1.b[q[0]]) / 2.0; P = []
    for u, v in zip(q, np.r_[q[1:], q[-1]]):
        t = np.clip(x, max(L1.a[u], L1.a[v]) + L1.gap / 2, min(L1.b[u], L1.b[v]) - L1.gap / 2) if u != v else x
        k = max(1, int(abs(t - x) / 1000 / G.h)); P += [L1.pos(u, x + (t - x) * i / k) for i in range(k)]; x = t
    P.append(L1.pos(e, x)); ends = [float(t) for t, o in ((L1.a[e], L1.a[e] <= 0), (L1.b[e], L1.b[e] >= G.L)) if o]; P += [L1.pos(e, t) for t in np.linspace(x, min(ends, key=lambda t: abs(t - x)), max(2, int(min(abs(t - x) for t in ends) / 1000 / G.h)))] if ends else []; P = np.array(P)
    if len(P) > 6000: P = P[np.unique(np.linspace(0, len(P) - 1, 6000).astype(int))]
    def cut_at(L):
        lab = np.array([-1 if (i := L.locate(p, 1)) is None else L.lab[i] for p in P]); ok = np.where(lab >= 0)[0]
        if not len(ok): return "shut", None
        A, B = lab[ok[0]], lab[ok[-1]]
        if A == B: return "open", None
        i = np.where(lab == A)[0].max(); j = [t for t in np.where(lab == B)[0] if t > i]; j = j[0] if j else len(P) - 1; k = j - 1
        while k > i and lab[k] == -1: k -= 1                        # several narrow places in a row: take the outermost
        return "cut", (k + j) // 2
    L = L1; res = None; hit = None; o = 1
    while L.n + o <= maxlev:                                      # double until the route is cut, then halve back
        N = L.up(o); w, i = cut_at(N)
        if w == "open": L = N; o = L.n; continue
        if w == "cut": hit = (N.n, i)
        if o == 1: break
        o //= 2; maxlev = min(maxlev, N.n - 1)
    if hit: mid = P[hit[1]]; res = dict(at=out_pt(G, mid), opening_mm=f"about {hit[0] * G.h:.1f}", _p=mid, _r=max(1.6 * hit[0] * G.h, 2.5 * G.h))
    if res is None: mid = P[-2 if len(P) > 1 else -1]; res = dict(at=out_pt(G, mid), opening_mm=f"wider than {maxlev * G.h:.0f} (no narrow place found; the point is where the route first sees the outside)", _p=mid, _r=None)
    pt = np.array(res["at"]); res["where"] = cyl_text(pt); res["comes_out_at"] = out_pt(G, P[-1]); res["nearest_parts"] = near_parts(metas, pt); res["route"] = [out_pt(G, p) for p in P[np.linspace(0, len(P) - 1, 8).astype(int)]]; return res
def find_block(L1, ra, rb, metas):
    """Where two regions that should be one come closest: the blockage."""
    from scipy.spatial import cKDTree
    def pts(r):
        i = np.where(L1.lab == r)[0]; i = i if len(i) < 400000 else i[:: len(i) // 400000 + 1]; a, b = L1.pos(i, L1.a[i]), L1.pos(i, L1.b[i]); m = (a + b) / 2; return np.concatenate([a, m, b, a * .75 + b * .25, a * .25 + b * .75])
    A, B = pts(ra), pts(rb); d, j = cKDTree(B).query(A); i = int(np.argmin(d)); mid = (A[i] + B[j[i]]) / 2; pt = np.array(out_pt(L1.G, mid)); return dict(at=pt.tolist(), where=cyl_text(pt), thickness_mm=round(float(d[i]), 1), nearest_parts=near_parts(metas, pt))

# ------------------------------------------------------------------ the test
def flood(items, chains, metas, h=0.8, outside=True, lo=None, hi=None, frame=None, links=(), may_join=(), max_holes=3, label="", say=print):
    """items [(id,V,F)] solids and plugs. chains [(fluid, segment name, [(probe name, xyz), ...])]: all probes of one chain must be one region.
    outside=True: the space round everything is a forbidden region. links [(fluid, a, b)]: chains joined by hand (tube bank). may_join: fluid pairs allowed to meet."""
    t0 = time.time(); G = Grid(items, h, lo, hi, frame); L1 = G.level1(); T = None if frame is None else np.linalg.inv(np.asarray(frame, float)); res = dict(label=label, step_mm=h, lines=G.ny * G.nz, crossings=G.crossings, stretches=len(L1.a), odd_lines=G.odd, chains=[], problems=[], passed=True)
    def place(L):
        N = {}
        for f, seg, pr in chains:
            for n, p in pr:
                N[seg, n] = None
                for q in np.atleast_2d(np.asarray(p, float)):
                    N[seg, n] = L.locate(q if T is None else T[:3, :3] @ q + T[:3, 3])
                    if N[seg, n] is not None: break
        return N
    N = place(L1); lab = lambda k: None if N[k] is None else int(L1.lab[N[k]]); sky = 0 if outside else None                       # stretch 0 is the corner line, which misses every part
    vol = np.zeros(0); bad = []
    def add(kind, **kw): kw = dict(kind=kind, **kw); res["problems"].append({k: v for k, v in kw.items() if not k.startswith("_")}); res["passed"] = False
    for f, seg, pr in chains:
        k = [(seg, n) for n, _ in pr]; r = [lab(q) for q in k]; P = dict(pr); e = dict(fluid=f, segment=seg, probes=[n for n, _ in pr], ok=True); res["chains"].append(e)
        for q, l in zip(k, r):
            if l is None: e["ok"] = False; pt = np.atleast_2d(np.array(P[q[1]], float))[0]; add("probe in metal", fluid=f, segment=seg, probe=q[1], at=pt.round(1).tolist(), where=cyl_text(pt), nearest_parts=near_parts(metas, pt))
        good = [(q, l) for q, l in zip(k, r) if l is not None]
        if not good: continue
        r0 = collections.Counter(l for _, l in good).most_common(1)[0][0]; e["region"] = r0; m = L1.lab == r0; e["volume_cm3"] = round(float((L1.b[m].astype(float) - L1.a[m]).sum() / UM * h * h / 1000), 1); done = set()
        for q, l in good:
            if l != r0 and l not in done: done.add(l); e["ok"] = False; add("not reached", fluid=f, segment=seg, probe=q[1], also_cut_off=[x[1] for x, y in good if y == l][1:], blocked=find_block(L1, r0, l, metas))
    # leaks and mixing: find, plug, look again
    allowed = {frozenset(p) for p in may_join}
    wide = set(); n_ = collections.Counter()
    while True:
        reg = {}; hit = None
        for f, seg, pr in chains:
            for n, _ in pr:
                l = lab((seg, n))
                if l is None: continue
                if l == sky and (f, seg, "outside") not in wide: hit = hit or (f, seg, n, "outside", N[seg, n], 0)
                for (f2, s2, n2, i2) in reg.get(l, []):
                    if f2 != f and frozenset((f, f2)) not in allowed and hit is None and l != sky and (f, seg, s2) not in wide: hit = (f, seg, n, f"{f2} ({s2}, {n2})", N[seg, n], i2, s2)
                reg.setdefault(l, []).append((f, seg, n, N[seg, n]))
        if hit is None: break
        f, seg, n, other, a, b = hit[:6]; res["passed"] = False; [c.update(ok=False) for c in res["chains"] if c["segment"] == seg and c["fluid"] == f]
        key = (f, seg, hit[6] if len(hit) > 6 else "outside"); n_[key] += 1
        if n_[key] > max_holes: add("more", fluid=f, segment=seg, probe=n, joined_with=other, text=f"still joined after {max_holes} holes were closed"); wide.add(key); continue
        H = find_hole(L1, [N[seg, n3] for f3, s3, p3 in chains if (f3, s3) == (f, seg) for n3, _ in p3 if N[seg, n3] is not None and L1.lab[N[seg, n3]] == L1.lab[a]][:4], b, metas); add("leak to outside" if other == "outside" else "fluids joined", fluid=f, segment=seg, probe=n, joined_with=other, hole={k: v for k, v in H.items() if k[0] != "_"})
        if H["_r"] is None: res["problems"][-1]["note"] = "too wide to plug, so holes behind it are not searched"; wide.add(key); continue
        G.plug_ball(H["_p"], H["_r"]); L1 = G.level1(); N = place(L1)
    import resource
    res["linked_by_hand"] = list(links); res["seconds"] = round(time.time() - t0, 1); res["peak_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024; res["_level"] = L1; res["_nodes"] = N; return res
def show(r, say=print):
    say(f"FLOOD {r['label']}: {'PASS' if r['passed'] else 'FAIL'}   step {r['step_mm']} mm, {r['lines'] / 1e6:.1f} M lines, {r['stretches'] / 1e6:.1f} M open stretches, {r['seconds']} s, {r['peak_MB']} MB" + (f", {r['odd_lines']} odd lines" if r["odd_lines"] else ""))
    for c in r["chains"]: say(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['fluid']:9s} {c['segment']}: {', '.join(c['probes'])}" + (f"  [{c['volume_cm3']} cm3]" if "volume_cm3" in c else ""))
    for l in r["linked_by_hand"]: say(f"  linked by hand, not tested here: {l}")
    for p in r["problems"]:
        q = p.get("hole") or p.get("blocked") or p; say(f"  PROBLEM {p['kind']}: {p.get('fluid', '')} in {p.get('segment', '')}, probe {p.get('probe', '')}" + (f" <-> {p['joined_with']}" if "joined_with" in p else "") + (f" {p['text']}" if "text" in p else ""))
        if "at" in q: say(f"      at {q['at']} ({q['where']})" + (f", opening {q['opening_mm']} mm" if "opening_mm" in q else "") + (f", seen from outside at {q['comes_out_at']}" if "comes_out_at" in q else "") + (f", blocked over {q['thickness_mm']} mm" if "thickness_mm" in q else "") + f"; nearest: {', '.join(q['nearest_parts'])}")
        if p.get("also_cut_off"): say(f"      also cut off: {p['also_cut_off']}")

# ------------------------------------------------------------------ wall thickness and running clearance
# ------------------------------------------------------------------ this engine
def setup(mods):
    """Chains (what must be connected), plugs and caps for the modules present. Everything from layout.PORTS."""
    import layout as L, cad; from solids import metas; from cad import pol, put, aim, shift, cyl, tube
    PLANE_A = np.array([pol(L.XA + s, .5 * (L.RA_IN + L.RA_OUT), t) for s in (-6, -12, 6, 12) for t in (10, 47, 95, 170, 250, 310)]); six = range(6)
    seg = {  # module: [(fluid, name, probes)]   a probe is a port name, or (name, point or list of points of which the first open one is used)
     "intake": [("air", "intake", [("behind the lip", np.array([pol(L.X_LIP + 16, r, t) for r in (394, 380, 360, 340) for t in (10, 47, 95, 170)])), ("plane A", PLANE_A)])],
     "cooler": [("air", "air side", [("plane A", PLANE_A), "CORE_AIR_IN"] + [f"BYP_{i}" for i in six]), ("helium", "cold side", ["HE_COLD_IN"]), ("helium", "hot side", ["HE_HOT_OUT"])],
     "core": [("air", "compressor", ["CORE_AIR_IN"] + [f"AIR_OUT_{i}" for i in six]), ("helium", "turbine", ["TURB_HE_IN", "TURB_HE_OUT"])],
     "pumps": [("hydrogen", "H2 pump", ["H2_PUMP_IN", "H2_PUMP_OUT"]), ("hydrogen", "H2 pump turbine", ["H2_TURB_IN", "H2_TURB_OUT"]), ("oxygen", "oxygen pump", ["LOX_PUMP_IN", "LOX_PUMP_OUT"]), ("hydrogen", "oxygen pump turbine", ["LOX_TURB_IN", "LOX_TURB_OUT"]), ("helium", "circulator", ["CIRC_IN", "CIRC_OUT"])],
     "heat": [("helium", "heater helium", ["HTR_HE_IN", "HTR_HE_OUT"]), ("hydrogen", "heater hydrogen", ["HTR_H2_IN"]), ("oxygen", "heater oxygen", ["HTR_LOX_IN"]), ("gas", "heater hot gas", ["HTR_GAS_OUT"]), ("helium", "exchanger B helium", ["HXB_HE_IN", "HXB_HE_OUT"]), ("hydrogen", "exchanger B hydrogen", ["HXB_H2_IN", "HXB_H2_OUT"]),
              ("helium", "exchanger A helium", ["HXA_HE_IN", "HXA_HE_OUT"]), ("hydrogen", "exchanger A hydrogen", ["HXA_H2_IN", "HXA_H2_OUT"])],
     "chambers": [("air", "air ring", [f"AIR_IN_{i}" for i in six]), ("oxygen", "oxygen ring", ["LOX_RING_IN"]), ("gas", "fuel ring", ["FUEL_RING_IN"]), ("hydrogen", "cooling ring", ["COOL_RING_IN"])],
     "thrust": [("hydrogen", "plug cooling", ["PLUG_H2_IN"])],
     "bypass": [("air", f"duct {i + 1}", [f"BYP_{i}", ("nozzle exit", np.array([pol(x, L.R_BYP1 + d, L.T_BYP[i]) for x in (3740, 3720, 3700, 3650, 3600) for d in (0, 15, -15, 30)]))]) for i in six] + [("hydrogen", f"burner fuel {i + 1}", [f"BYPFUEL_{i}"]) for i in six if f"BYPFUEL_{i}" in L.P],
     "lines": [("air", f"air pipe {i + 1}", [f"AIR_OUT_{i}", f"AIR_IN_{i}"]) for i in six] + [("helium", "cooler to heater", ["HE_HOT_OUT", "HTR_HE_IN"]), ("helium", "heater to turbine", ["HTR_HE_OUT", "TURB_HE_IN"]), ("helium", "turbine to exchanger B", ["TURB_HE_OUT", "HXB_HE_IN"]), ("helium", "exchanger B to A", ["HXB_HE_OUT", "HXA_HE_IN"]),
              ("helium", "exchanger A to circulator", ["HXA_HE_OUT", "CIRC_IN"]), ("helium", "circulator to cooler", ["CIRC_OUT", "HE_COLD_IN"]), ("hydrogen", "tank to pump", ["H2_TANK", "H2_PUMP_IN"]), ("hydrogen", "pump to exchanger A", ["H2_PUMP_OUT", "HXA_H2_IN"]), ("hydrogen", "exchanger A to B", ["HXA_H2_OUT", "HXB_H2_IN"]),
              ("hydrogen", "exchanger B to turbines and cooling", ["HXB_H2_OUT", "H2_TURB_IN", "LOX_TURB_IN", "COOL_RING_IN", "PLUG_H2_IN"] + [f"BYPFUEL_{i}" for i in six if f"BYPFUEL_{i}" in L.P]), ("hydrogen", "turbines to heater", ["H2_TURB_OUT", "LOX_TURB_OUT", "HTR_H2_IN"]), ("oxygen", "tank to pump", ["LOX_TANK", "LOX_PUMP_IN"]), ("oxygen", "pump to ring and heater", ["LOX_PUMP_OUT", "LOX_RING_IN", "HTR_LOX_IN"]), ("gas", "heater to fuel ring", ["HTR_GAS_OUT", "FUEL_RING_IN"])]}
    for m, extra in DEEP(L, mods).items():
        for f, name, pr in extra:
            if m in mods: k = [i for i, s in enumerate(seg[m]) if s[1] == name]; (seg[m][k[0]][2].extend(pr) if k else seg[m].append((f, name, list(pr))))
    def pt(name):
        q = L.P[name]; own = q["owner"] in mods
        if name == "CORE_AIR_IN": return np.array([pol(L.XB - (d if own else -d), r, t) for d in (5, 9, 2) for r in (170, 185, 150, 120) for t in (7, 52, 100, 200, 290)])
        return np.array([q["pos"] - (1 if own else -1) * d * q["dir"] for d in (4, 6, 9)])
    C = []; caps = {}
    for m in mods:
        for f, name, pr in seg.get(m, []): C.append([f, f"{m}: {name}", {(p if isinstance(p, str) else p[0]): (pt(p) if isinstance(p, str) else p[1]) for p in pr}])
    go = True                                                       # join chains that share a port or plane A
    while go:
        go = False
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                if C[i][0] == C[j][0] and (set(C[i][2]) & set(C[j][2]) - {"nozzle exit", "behind the lip"}): C[i][2].update(C[j][2]); C[i][1] += " + " + C[j][1]; del C[j]; go = True; break
            if go: break
    for n, q in L.P.items():
        have = [w in mods for w in (q["owner"], q["user"])]
        if any(have) and not all(have):                             # cap on the empty side
            s = 1 if have[0] else -1; r = q["ri"] + min(2.5, .8 * (q["ro"] - q["ri"]) + 1); caps["_cap_" + n] = put(cyl(r, 0, 2.5, 72), aim(q["pos"], s * q["dir"]))
    if ("intake" in mods) != ("cooler" in mods): x = L.XA + (0 if "intake" in mods else -2.5); caps["_cap_plane_A"] = tube(L.RA_OUT + 1.5, L.RA_IN_ID - 3, x, x + 2.5, 144)
    if "intake" in mods: caps["_plug_mouth"] = cyl(L.R_LIP + 8, L.X_LIP + 8, L.X_LIP + 11, 144)
    if "chambers" in mods:
        for k in range(12): caps[f"_plug_chamber_{k + 1}"] = put(cyl(L.CH_RI + 1, 0, 5, 72), L.chamber_frame(k))
    if "thrust" in mods: caps["_plug_base"] = cyl(L.R_PLUG1 + 6, L.X_PLUG1 - .01, L.X_PLUG1 + 3, 96)
    if "bypass" in mods:
        for i in six:                                                # disc that covers the whole mouth of the nozzle, wherever the builder ended it
            b = next((p["bbox"] for p in metas(["bypass"]) if p["id"] == f"byp_{i}_nozzle"), [0, 0, 0, 3760, 0, 0]); R_ = 25 + max(90, .5 * np.hypot(*(np.array(b[4:6]) - b[1:3])) if i == 0 else 0); caps[f"_plug_bypass_{i + 1}"] = put(cyl(max(R_, 130), b[3] - .3, b[3] + 3, 72), shift(*pol(0, L.R_BYP1, L.T_BYP[i])))
    more, skip = PLUGS(L, mods); caps.update(more); return [(f, s, list(p.items())) for f, s, p in C], caps, skip
def DEEP(L, mods):
    """Extra probes deep inside modules (points from the builders' own constants)."""
    import importlib; o = {}; from cad import rx
    if "chambers" in mods:
        c = importlib.import_module("chambers"); F = L.chamber_frame(0); at = lambda x, r, t: (F @ rx(t) @ np.array([x, r, 0, 1]))[:3]; n, r0, t0 = c.ELEM[1]
        o["chambers"] = [("oxygen", "oxygen ring", [("chamber 1 oxygen tube", np.array([at(x, r0, t0 + 360 * k / n) for x in (-6, -10, -14) for k in range(3)]))]), ("gas", "fuel ring", [("chamber 1 fuel ring round an oxygen tube", np.array([at(x, r0 + .5 * (c.POST_R + c.SLV_I), t0 + 360 * k / n) for x in (-3, -6, -1.5) for k in range(3)])), ("chamber 1 fuel cavity", np.array([at(x, r, t) for x in (-27, -24, -30) for r in (16, 26, 33) for t in (7, 22, 40)]))]),
                         ("hydrogen", "cooling ring", [("chamber 1 wall channel", np.array([at(120, L.CH_RI + c.HOTWALL + c.CH_DEPTH / 2 + d, 360 * k / c.N_PITCH + e) for k in range(3, 9) for d in (0, -1, 1) for e in (0, 180 / c.N_PITCH)]))])]
    return o
def PLUGS(L, mods):
    """Extra plugs where fluids are meant to meet, and parts left out (id patterns). Returns ({name: solid}, [patterns]). Positions come from the builders' own constants."""
    import importlib, cad; from cad import cyl, put, rx, aim, shift, U, er; P = {}; mod = lambda m: importlib.import_module(m)
    if "heat" in mods:                                              # the inside of the burner liner: hydrogen and oxygen leave the face plate and the film holes into it, hot gas starts behind it
        h = mod("heat"); P["_plug_heater_burner"] = put(cyl(h.RLIN + .3, h.XFACE, h.XFACE + 73, 72), rx(L.PODS["Helium heater"]) @ shift(0, L.R_POD))
    if "chambers" in mods:                                          # cooling hydrogen joins the fuel gas through 12 radial holes per chamber
        c = mod("chambers"); m = U([put(cyl(c.D_H2 / 2 + .5, 34, 39, 12), rx(30 * k) @ aim((-27, 0, 0), (0, 1, 0))) for k in range(12)]); P.update({f"_plug_crossings_{k + 1}": put(m, L.chamber_frame(k)) for k in range(12)})
    if "bypass" in mods:                                            # mouths of the fuel spray holes
        b = mod("bypass"); q = [put(cyl(1.4, s * 2.7 if s > 0 else -9, 9 if s > 0 else -2.7, 12), aim((0, 0, 0), (0, 1, 0), (1, 0, 0)) @ aim((r, 0, 0), (0, 1, 0))) for r in (28, 37, 46, 55, 64, 73) for s in (1, -1)]; m = U([put(p, shift(b.X_BAR) @ rx(a)) for p in q for a in b.A_BAR]); P.update({f"_plug_spray_{i + 1}": put(m, rx(t) @ shift(0, L.R_BYP1)) for i, t in enumerate(L.T_BYP)})
    return P, []
def tris(m): q = m.to_mesh(); return np.asarray(q.vert_properties)[:, :3].astype(float), np.asarray(q.tri_verts).astype(np.int64)
def load(mods, skip=(), only=None):
    import solids, fnmatch
    M = [p for p in solids.metas(mods) if not any(fnmatch.fnmatch(p["id"], s) for s in skip) and (only is None or p["id"] in only)]; o = []
    FF = {}                                                          # one face list per shape
    for p in M: k = (p["module"], p["proto"]); z = solids.proto(*k); T = np.array(p["M"]); F = FF.setdefault(k, z["f"].astype(np.int64) if k not in FF else None); o.append((p["id"], z["v"] @ T[:3, :3].T + T[:3, 3], F))
    solids._P.clear()
    return o, M
def engine(mods=None, h=0.8, zone=None, **k):
    """zone = (name, frame, lo, hi, chain filter): only what lies in this box, in a turned frame, with a finer step."""
    import solids
    have = sorted(m for m in os.listdir(solids.C) if os.path.exists(f"{solids.C}/{m}/meta.json")); mods = [m for m in (mods or have) if m in have]; C, caps, skip = setup(mods); links = []
    if zone:
        nm, fr, lo, hi, keep = zone; T = np.linalg.inv(fr); lo, hi = np.array(lo, float), np.array(hi, float); inside = lambda q: (lambda w: ((w > lo) & (w < hi)).all())(T[:3, :3] @ q + T[:3, 3])
        C = [c for c in C if keep(c) and any(inside(q) for q in np.atleast_2d(c[2][0][1]))]; C = [(f, s, [p for p in pr if any(inside(q) for q in np.atleast_2d(p[1]))]) for f, s, pr in C]
        k.update(frame=fr, lo=lo, hi=hi); P = [q for q in solids.metas(mods)]; near = set()
        for q in P:
            b = np.array(q["bbox"]); c = np.array([[b[i], b[1 + j], b[2 + l]] for i in (0, 3) for j in (0, 3) for l in (0, 3)]) @ T[:3, :3].T + T[:3, 3]
            if (c.min(0) < hi).all() and (c.max(0) > lo).all(): near.add(q["id"])
        it, M = load(mods, skip, near)
    else: it, M = load(mods, skip)
    if "cooler" in mods and not zone: links.append("helium: cooler inner headers to outer headers through the tubes (tubes are thinner than this step; see the local cooler run)")
    r = flood(it + [(n, *tris(m)) for n, m in caps.items()], C, M, h, links=links, label=(zone[0] + " in " if zone else "") + "+".join(mods), **k); r["modules"] = mods; r["parts"] = len(M); r["virtual_plugs"] = sorted(caps); r["left_out"] = list(skip); return r
def zones():
    """Boxes for fine runs: each pod, one chamber, one bypass duct, the core."""
    import layout as L; from cad import rx, shift; Z = {}
    own = lambda *w: (lambda c: any(x in c[1] for x in w))
    for n, key, w in (("exchanger_a", "Exchanger A", "exchanger A "), ("exchanger_b", "Exchanger B", "exchanger B "), ("heater", "Helium heater", "heater "), ("h2_pump", "H2 pump", "H2 pump"), ("oxygen_pump", "Oxygen pump", "oxygen pump"), ("circulator", "Helium circulator", "circulator")):
        fr = rx(L.PODS[key]) @ shift(0, L.R_POD); Z[n] = (["heat" if n[:3] in ("exc", "hea") else "pumps"], .5, (n, fr, (2525, -135, -130), (3100, 118, 130), own(": " + w)))
    Z["core"] = (["core"], .6, ("core", np.eye(4), (2490, -250, -250), (3100, 250, 250), own("core: "))); Z["duct"] = (["bypass"], .6, ("duct", rx(0), (2485, 370, -125), (3790, 660, 125), own("bypass: ")))
    Z["chamber"] = (["chambers"], .35, ("chamber", L.chamber_frame(0), (-140, -110, -110), (262, 110, 110), own("chamber 1 "))); return Z
def local(module, box=None, part=None, h=.22, probes=(), pad=2.0, frame=None, label=None, **k):
    """Fine test of one box. The box faces count as walls. Without probes it lists the separate open regions, which is how to find probe points."""
    it, M = load([module] if isinstance(module, str) else module); lo, hi = (np.array(box[:3], float), np.array(box[3:], float)) if box is not None else (lambda b: (np.array(b[:3]) - pad, np.array(b[3:]) + pad))(next(p["bbox"] for p in M if p["id"] == part))
    C = {}; [C.setdefault((f, f), []).append((n, p)) for n, f, p in probes]; r = flood(it + list(k.pop("extra", [])), [(f, s, p) for (f, s), p in C.items()], M, h, outside=False, lo=lo, hi=hi, frame=frame, label=label or f"local {module} {part or ''}", **k)
    L1 = r["_level"]; sz = np.bincount(L1.lab, weights=(L1.b - L1.a.astype(float))) * h * h / 1e6; top = np.argsort(sz)[::-1][:12]; r["regions"] = []
    for t in top:
        if sz[t] > 1e-3: i = np.where(L1.lab == t)[0]; j = i[np.argmax(L1.b[i] - L1.a[i])]; r["regions"].append(dict(volume_cm3=round(float(sz[t]), 3), stretches=len(i), point=out_pt(r["_level"].G, L1.pos(j)), middle=out_pt(r["_level"].G, L1.pos(i[:: len(i) // 20000 + 1]).mean(0))))
    return r
def save(r, f="flood.json"):
    os.makedirs(f"{R}/checks", exist_ok=True); json.dump({k: v for k, v in r.items() if k[0] != "_"}, open(f"{R}/checks/{f}", "w"), indent=1, default=str)
ROTOR = ("rotor", "shaft", "impeller", "turbine_disc", "disc_", "blisk", "inducer", "spacer", "tie", "blades")       # default name patterns; replaced per module in ROTORS
ROTORS = {   # module: (rotating parts, parts that are allowed to touch them)   regular expressions on part ids
 "core": (r"core_(shaft|front_nut|rotor_blades|disc|tie_rod|tie_nut|comp_nut|turb_disc|turb_blades|rear_sleeve|seal_sleeve|speed_wheel|rear_nut|\w*bearing_inner)", r"bearing_(roll|cage|outer)"),
 "pumps": (r"pumps_(h2|lox|circ|he)_(shaft$|shaft_nut|\w*_nut|\w*brg_inner|inducer|impeller|spacer|piston|wheel|wheel_spacer|wheel_seat|seal_spacer|magnet|rear_sleeve|rear_spacer)", r"brg_(ball|cage|outer)|bracket|clamp|band|link"),
 "intake": (r"intake_(motor_rotor|drive_screw|screw_bearing_inner|drive_locknut)", r"bearing|ball_nut")}
def shaft_report(mods=("core", "pumps")):
    import solids, re
    o = {}
    for m in mods:
        M = solids.metas([m]); pat = ROTORS.get(m); rot = [p for p in M if (re.search(pat[0], p["id"]) if pat else any(w in p["id"] for w in ROTOR))]; ids = {p["id"] for p in rot}; ok = re.compile(pat[1]) if pat else re.compile("bearing|ball|roller|cage|race|seal")
        if M: r = clearance(rot, [p for p in M if p["id"] not in ids and not ok.search(p["id"])]); o[m] = dict(rotating=len(rot), **r)
    return o
def wall_report(mods=None, n=2000):
    """Thinnest wall per module; each shape is tested once."""
    import solids
    o = {}
    for m in mods or sorted(os.listdir(solids.C)):
        P = {}; [P.setdefault(p["proto"], p) for p in solids.metas([m])]; w = walls([(p["id"], solids.proto(m, k)["v"], solids.proto(m, k)["f"]) for k, p in P.items()], n); by = {p["id"]: p for p in P.values()}; o[m] = [dict(q, at=(np.array(by[q["id"]]["M"]) @ np.r_[q["at"], 1])[:3].round(1).tolist(), material=by[q["id"]]["material"], name=by[q["id"]]["name"]) for q in w[:12]]
    return o
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("mods", nargs="*"); a.add_argument("--module"); a.add_argument("--zone", help="fine run of one place: exchanger_a exchanger_b heater h2_pump oxygen_pump circulator core duct chamber"); a.add_argument("--with", dest="also", default="", help="extra modules for --zone, comma separated"); a.add_argument("--box", nargs=6, type=float); a.add_argument("--part"); a.add_argument("--step", type=float); a.add_argument("--probe", action="append", default=[])
    a.add_argument("--walls", action="store_true", help="thinnest walls per module"); a.add_argument("--shafts", action="store_true", help="rotating against static parts"); a.add_argument("--o"); a.add_argument("--holes", type=int, default=3); a.add_argument("--cache", help="read parts from this copy of out/_cache"); q = a.parse_args()
    if q.cache: import solids; solids.C = os.path.abspath(q.cache)
    mods = [m for m in q.mods if m != "all"] or None
    if q.walls: print(json.dumps(wall_report(mods), indent=1))
    elif q.shafts: print(json.dumps(shaft_report(), indent=1))
    elif q.zone:
        m, h, z = zones()[q.zone]; r = engine(m + [x for x in q.also.split(",") if x], q.step or h, zone=z, max_holes=q.holes); show(r); save(r, q.o or f"flood_zone_{q.zone}.json"); sys.exit(not r["passed"])
    elif q.module:
        P = [(lambda s: (s[0], s[1], [float(c) for c in s[2].split(",")]))(p.split(":")) for p in q.probe]; r = local(q.module, q.box, q.part, q.step or .22, P); show(r); [print("  region", g) for g in r["regions"]]; save(r, q.o or f"flood_local_{q.module}.json")
    else: r = engine(mods, q.step or .8, max_holes=q.holes); show(r); save(r, q.o or ("flood.json" if mods is None else "flood_" + "_".join(mods) + ".json")); sys.exit(not r["passed"])
