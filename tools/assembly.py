"""Works out how the engine goes together and proves it.   python3 tools/assembly.py [selftest | <module> ... | engine]   (no argument = engine)
Method: take the finished thing apart. Find a part (or a bench unit) that can leave along one straight line, or two, without its solid passing through anything still there; repeat; reverse the order.
tools/sweepkit.py tests every distance of a straight move at once. Taking parts away never creates a new obstacle, so the search needs no guessing back and forth.
Writes out/assembly.json, checks/assembly_report.json, checks/assembly_blockers.md (engine run) or run/scratch/assembly/<module>.json (module run). Pair results are kept in run/scratch/assembly/pairs.pkl by geometry hash."""
import sys, os, json, re, copy, glob, time, hashlib, pickle, collections, itertools, threading
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np, sweepkit as K, solids
from concurrent.futures import ThreadPoolExecutor
SCR = f"{R}/run/scratch/assembly"; os.makedirs(SCR, exist_ok=True); THREADS = 3; X = np.array([1., 0, 0])
FAST = re.compile(r"bolt|screw|nut|washer|stud|rivet|(?<!s)pin(_|$)|dowel|vclamp|clamp|clip|plug_(small|cap)", re.I)
ELASTIC = re.compile(r"snap|circlip|retaining_?ring|retainer_ring|spring|o_?ring(?!s?_?(pipe|line))|piston_?ring|seal|lockwire|cable|harness|clip|wire|sleeve_glass|blanket", re.I)
RANK = ["cooler", "core", "heat", "pumps", "thrust", "chambers", "bypass", "lines", "intake", "small"]        # order in which modules normally go on (the cooler's rear wall is the base)
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
def radial(c): r = np.hypot(c[1], c[2]); return np.array([0, c[1] / r, c[2] / r]) if r > 15 else None

class Pairs:
    """Remembered sweep results, keyed by the two shapes, their relative position and the direction."""
    def __init__(s, name="engine"):
        s.path, s.new, s.lock, s.tested, s.hits = f"{SCR}/pairs_{name}.pkl", 0, threading.Lock(), 0, 0; s.d = {}
        for f in (sorted(glob.glob(f"{SCR}/pairs_*.pkl")) if "proof" not in name else [s.path]):
            if (name == "engine" and "proof" not in f) or f == s.path:
                try: s.d.update(pickle.load(open(f, "rb")))
                except Exception: pass
        s.t = time.time()
    def save(s):
        if s.new:
            with s.lock: d = dict(s.d)
            pickle.dump(d, open(s.path + ".tmp", "wb"), 4); os.replace(s.path + ".tmp", s.path); s.new = 0; s.t = time.time()
class World:
    def __init__(s, metas, pairs=None, turn=0.0):
        K.warm(); s.turn = turn; s.m = metas; s.n = len(metas); s.pairs = pairs or Pairs(); s.M = np.array([p["M"] for p in metas], float).reshape(-1, 4, 4); s.Mi = np.linalg.inv(s.M) if s.n else s.M
        s.id = {p["id"]: i for i, p in enumerate(metas)}; s.pr = {}; s.key = []; lo, hi = [], []
        for p in metas:
            k = (p["module"], p["proto"])
            if k not in s.pr:
                z = solids.proto(*k) if "solid" not in p else p["solid"]; v = np.asarray(z["v"], float); f = np.asarray(z["f"]).astype(np.int64)
                s.pr[k] = dict(v=v, f=f, h=hashlib.md5(v.astype(np.float32).tobytes() + f.astype(np.uint32).tobytes()).digest()[:8], lo=v.min(0), hi=v.max(0))
            q = s.pr[k]; s.key.append(k); lo.append(q["lo"]); hi.append(q["hi"])
        lo, hi = np.array(lo), np.array(hi); c = np.stack([np.where(np.array(b), hi, lo) for b in itertools.product((0, 1), repeat=3)], 1)
        s.C = np.einsum("nij,nkj->nki", s.M[:, :3, :3], c) + s.M[:, None, :3, 3]; s.bb = np.concatenate([s.C.min(1), s.C.max(1)], 1); s.touch = None; s.fit = {}
    def pair(s, i, j, d, off, fine):
        """Blocked distances of i moving along +-d (starting from off) past j."""
        a, b = s.pr[s.key[i]], s.pr[s.key[j]]; dl = s.M[i, :3, :3].T @ d; k = np.argmax(np.abs(dl) > 1e-6); sg = 1 if dl[k] > 0 else -1; dl = dl * sg
        T = s.M[j].copy(); T[:3, 3] -= off; T = s.Mi[i] @ T; key = hashlib.md5(a["h"] + b["h"] + (np.round(T[:3], 3) + 0.).tobytes() + (np.round(dl, 5) + 0.).tobytes()).digest(); r = s.pairs.d.get(key)
        big = (np.minimum(a["hi"] - a["lo"], b["hi"] - b["lo"]).max() > 220)
        if r is None or (fine and not r[0]) :
            t0 = time.time(); VB = b["v"] @ T[:3, :3].T + T[:3, 3]; co = 0 if fine or not big else 250000; iv, v0, h = K.profile(a["v"], a["f"], VB, b["f"], dl, co, turn=s.turn)
            r = (h <= K.FINE + 1e-9, tuple(map(tuple, np.round(iv, 2).tolist())), round(v0, 2)); s.pairs.d[key] = r; s.pairs.new += 1; s.pairs.tested += 1; s.big = max(getattr(s, 'big', (0,)), (round(time.time() - t0, 2), s.m[i]['id'], s.m[j]['id'], h, fine))
        else: s.pairs.hits += 1
        if r[2] > K.TOL and not np.any(off): s.fit[tuple(sorted((i, j)))] = r[2]
        iv = np.array(r[1], float).reshape(-1, 2); return r[0], (iv if sg > 0 else -iv[:, ::-1])
    def first(s, i, j, d, off, L):
        fine, iv = s.pair(i, j, d, off, False); q = K.first_block(iv, 1, L)
        if q is None and not fine: q = K.first_block(s.pair(i, j, d, off, True)[1], 1, L)
        return q
    def near(s, G, O, d, off=0., L=np.inf):
        """Pairs (g, o) whose boxes meet somewhere on the way, nearest first."""
        B = K.basis(d); G, O = np.asarray(G), np.asarray(O)
        if not len(O) or not len(G): return []
        g = (s.C[G] + off) @ B.T; o = s.C[O] @ B.T; gl, gh, ol, oh = g.min(1), g.max(1), o.min(1), o.max(1); gz = min(L, 1e9)
        m = np.ones((len(G), len(O)), bool)
        for k in (0, 1): m &= (gl[:, None, k] < oh[None, :, k] - 1e-3) & (ol[None, :, k] < gh[:, None, k] - 1e-3)
        m &= (oh[None, :, 2] > gl[:, None, 2] + 1e-3) & (ol[None, :, 2] < gh[:, None, 2] + gz); a, b = np.nonzero(m); q = np.argsort(ol[b, 2] - gh[a, 2], kind="stable"); return [(int(G[a[k]]), int(O[b[k]])) for k in q]
    def block(s, G, O, d, off=np.zeros(3), L=np.inf, every=False, ex=None, prefer=(), least=None):
        """First thing in the way (part, blocked part, distance) or None. every=True: list of all."""
        P = s.near(G, O, d, off, L); out = []
        if s.touch is not None: P.sort(key=lambda p: p[1] not in s.touch[p[0]])          # what it touches is most likely in the way
        if ex is None or len(P) < 12:
            for g, o in P:
                q = s.first(g, o, d, off, L)
                if q is not None:
                    out.append((g, o, q))
                    if not every or (least is not None and q < least): return out if every else out[0]
            return out if every else None
        n = len(P) if every else 24
        for a in range(0, len(P), n):
            for (g, o), q in zip(P[a:a + n], ex.map(lambda p: s.first(p[0], p[1], d, off, L), P[a:a + n])):
                if q is not None: out.append((g, o, q))
            if out and not every: return min(out, key=lambda x: x[2])
        return out if every else None
    def out_dist(s, G, O, d, off=0., pad=12.):
        """Shortest travel after which the box of G is clear of the boxes of O (the whole line is already known to be free)."""
        b = s.bb[list(G)]; lo = b[:, :3].min(0) + off - pad; hi = b[:, 3:].max(0) + off + pad; o = s.bb[list(O)]
        if not len(o): return 60.
        a0, a1 = np.zeros(len(o)), np.full(len(o), 1e9)
        for k in range(3):
            if abs(d[k]) < 1e-9: m = (lo[k] < o[:, k + 3]) & (o[:, k] < hi[k]); a1 = np.where(m, a1, -1); continue
            p, q = (o[:, k] - hi[k]) / d[k], (o[:, k + 3] - lo[k]) / d[k]; a0 = np.maximum(a0, np.minimum(p, q)); a1 = np.minimum(a1, np.maximum(p, q))
        m = a1 > a0; t = 0.
        for q0, q1 in sorted(zip(a0[m], a1[m])):
            if q0 <= t + 1e-9: t = max(t, q1)
        return float(np.ceil(max(t, 30.)))
    def contacts(s, ex):
        """Which parts really touch in the finished engine (gap up to 0.08 mm), exact solids; remembered by geometry."""
        import check; f = SCR + "/touch_" + "_".join(sorted({p["module"] for p in s.m}))[:80] + ".pkl"
        try: C = pickle.load(open(f, "rb"))
        except Exception: C = {}
        P = check.near(s.m)
        def one(p):
            i, j = map(int, p); a, b = s.pr[s.key[i]]["h"], s.pr[s.key[j]]["h"]; k = hashlib.md5(a + b + (np.round((s.Mi[i] @ s.M[j])[:3], 3) + 0.).tobytes()).digest()
            if k not in C: C[k] = check.pair(s.m[i], s.m[j])
            return i, j, C[k]
        nb = collections.defaultdict(set)
        for i, j, (v, g) in ex.map(one, P):
            if v is not None and g <= .08: nb[i].add(j); nb[j].add(i)
        pickle.dump(C, open(f, "wb"), 4); s.touch = nb; return nb

# ---------- hints written by the builders
def hints(metas):
    """src/why/<module>.json -> per part: order, direction it arrives from, bench name, family."""
    H = {}; bad = []
    for mod in {p["module"] for p in metas}:
        f = f"{R}/src/why/{mod}.json"
        if not os.path.exists(f): continue
        try: W = json.load(open(f))
        except Exception as e: bad.append((mod, str(e)[:80])); continue
        W = W.get("families", W) if isinstance(W, dict) else {}
        for fam, w in W.items():
            if not isinstance(w, dict) or "match" not in w: continue
            a = w.get("assembly") or {}; rg = re.compile(w["match"])
            for p in metas:
                if p["module"] == mod and p["id"] not in H and rg.search(p["id"]): H[p["id"]] = dict(family=fam, order=a.get("order"), frm=a.get("arrives_from"), bench=(a.get("bench") or "").strip(), seats=a.get("seats_on") or [])
    return H, bad
def hint_dir(frm, M, c):
    try:
        if frm is None: return None
        if isinstance(frm, str):
            t = frm.lower(); g = re.search(r"([+-])\s*([xyz])", t)
            if g: v = np.eye(3)["xyz".index(g[2])] * (1 if g[1] == "+" else -1); return unit(M[:3, :3] @ v) if "local" in t or "own" in t else v
            if "out" in t or "radial" in t: r = radial(c); return None if r is None else (-r if "inside" in t else r)
            return None
        v = np.array(frm, float); return unit(v) if v.shape == (3,) and np.linalg.norm(v) > 1e-6 else None
    except Exception: return None
def flats(q):
    """Normals of the largest flat faces of a shape (they are the contact faces of flanges, pads and feet)."""
    if "fl" not in q:
        t = q["v"][q["f"]]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(n, axis=1); m = a > 1e-6; n = n[m] / a[m, None]; k = np.round(n, 2); u, inv = np.unique(k, axis=0, return_inverse=True); w = np.bincount(inv.ravel(), a[m]); o = np.argsort(-w)[:5]; q["fl"] = [unit(u[i]) for i in o if np.linalg.norm(u[i]) > .5]
    return q["fl"]
def directions(w, G, H):
    """Candidate ways out: the builder's hint, own axis, engine axis, straight outwards, across, and square to the largest flat faces."""
    b = w.bb[G]; c = (b[:, :3].min(0) + b[:, 3:].max(0)) / 2; D = []; big = max(G, key=lambda i: np.prod(w.bb[i, 3:] - w.bb[i, :3])); r = radial(c)
    if len(G) == 1:
        i = G[0]; h = hint_dir(H.get(w.m[i]["id"], {}).get("frm"), w.M[i], c); D += [h] if h is not None else []; A = w.M[i, :3, :3]; F = [A @ n for n in flats(w.pr[w.key[i]])]
        if FAST.search(w.m[i]["id"]): D += [A[:, 0], -A[:, 0]]
        D += [X, -X] + ([r, -r] if r is not None else []) + [A[:, 0], -A[:, 0]]
        for n in F[:4]: D += [n, -n]
        for a, b_ in itertools.combinations(F[:4], 2):
            for v in (np.cross(a, b_), -np.cross(a, b_), -(a + b_), a + b_):
                if np.linalg.norm(v) > .2: D.append(unit(v))
        D += [A[:, 1], -A[:, 1], A[:, 2], -A[:, 2]]
    else:
        for i in G:
            h = hint_dir(H.get(w.m[i]["id"], {}).get("frm"), w.M[i], c)
            if h is not None: D.append(h)
        D = [d for d, _ in collections.Counter(tuple(np.round(d, 3)) for d in D).most_common(3)]; D = [unit(d) for d in D]; D = [X, -X] + ([r, -r] if r is not None else []) + D; A = w.M[big, :3, :3]; D += [A[:, 0], -A[:, 0], A[:, 1], -A[:, 1], A[:, 2], -A[:, 2]] + [A @ n for n in flats(w.pr[w.key[big]])[:4]]
    if r is not None: t = np.cross(X, r); D += [t, -t, unit(r + X), unit(r - X)]
    else: D += [np.array(v, float) for v in ((0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    U = []
    for d in D:
        d = unit(d)
        if not any(d @ u > .9999 for u in U): U.append(d)
    return U[:26]

plain = lambda n: re.sub(r"\s*\(?\b\d+[a-z]?\)?(\s*(of|,|-)\s*\d+)*\s*$", "", n).strip()
class Item:
    """One thing that moves as a whole: a part, or a finished bench unit."""
    def __init__(s, w, G, H, name=None, unit_id=None, rank=0.): s.G, s.name, s.unit = list(G), name or w.m[G[0]]["name"], unit_id; s.D = directions(w, s.G, H); s.watch = {}; s.free = None; s.rank = rank; p = w.m[G[0]]; s.fam = (H.get(p["id"], {}).get("family") or plain(p["name"]), p["proto"] if not unit_id else re.sub(r"\d+", "#", unit_id)); s.fast = not unit_id and bool(FAST.search(p["id"])); s.elastic = not unit_id and bool(ELASTIC.search(p["id"]) or "Cable" in p["material"])

    def fresh(s): c = copy.copy(s); c.watch = {}; c.free = None; return c
def groupname(w, its): b = max(its, key=lambda i: max(np.prod(np.ptp(w.bb[g].reshape(2, 3), axis=0)) for g in i.G)); return plain(b.name) + " set"

def plan(w, items, ex, log=print, where="", deep=True, opener=None):
    """Takes `items` apart; returns the assembly steps in order (first = base) and the failures."""
    N = len(items); own = {g: k for k, it in enumerate(items) for g in it.G}; left = set(range(N)); steps = []; fails = []; t0 = time.time(); nb = [set() for _ in items]; vol = [float(np.prod(np.ptp(np.concatenate([w.bb[i.G][:, :3], w.bb[i.G][:, 3:]]), axis=0))) for i in items]
    for k, it in enumerate(items):
        for g in it.G: nb[k] |= {own[j] for j in w.touch[g] if j in own}
        nb[k].discard(k)
    others = lambda k, S: [g for q in S if q != k for g in items[q].G]
    base = min(range(N), key=lambda k: (items[k].fast, items[k].rank, -vol[k])) if N else None
    def look(k):
        it = items[k]
        if it.free is not None: return
        O = None
        for a, d in enumerate(it.D):
            if it.watch.get(a) in left: continue
            O = others(k, left) if O is None else O; b = w.block(it.G, O, d)
            if b is None: it.free = [(d, None)]; return
            it.watch[a] = own[b[1]]
    def strands(k):
        """Would taking k away leave something hanging in the air (or is k itself not held by anything left)?"""
        rest = left - {k}
        if not rest: return 0
        if not (nb[k] & rest): return 2
        c = nb[k] & rest; a = next(iter(c)); seen = {a}; todo = [a]
        while todo:
            for q in nb[todo.pop()]:
                if q in rest and q not in seen: seen.add(q); todo.append(q)
        return 0 if c <= seen else 1
    def two(k, quick=False):
        it = items[k]; O = others(k, left)
        for d1 in it.D[:8 if quick else 18]:
            b = w.block(it.G, O, d1, every=True, least=1.0); s = min((q[2] for q in b), default=None)
            if s is None or s < 1.0: continue
            s -= .3; c = [s] + [x for x in (s * .5, 8., 15., 30., 60., 120., 250.) if .8 < x < s - 1]
            for L in c[:2 if quick else 6]:
                for d2 in it.D[:10 if quick else 22]:
                    if abs(d1 @ d2) > .985: continue
                    if w.block(it.G, O, d2, off=d1 * L) is None: return [(d1, round(float(L), 2)), (d2, None)]
        return None
    def tryall(T, q):
        for a in range(0, len(T), THREADS):                # most recently fitted first; stop at the first that comes out
            c = T[a:a + THREADS]; F = []
            for k, r in zip(c, ex.map(lambda k: two(k, q), c)):
                if r: items[k].free = r; F.append(k)
            if time.time() - w.pairs.t > 45: w.pairs.save()
            if F: return F
        return []
    def take(ks, status="proven", note=""):
        mv = []
        for k in ks:
            it = items[k]; O = others(k, left); legs = []; off = np.zeros(3)
            for d, L in it.free: L = w.out_dist(it.G, O, d, off) if L is None else L; legs.append((d, L)); off = off + d * L
            seat = set()
            if status != "failed":
                for g, o, q in w.block(it.G, O, -it.free[0][0], L=.4, every=True):
                    if q < .15 and o in w.touch[g]: seat.add(o)
            if not seat: seat = {o for g in it.G for o in w.touch[g] if own.get(o) in left and own[o] != k and own[o] not in ks}
            a = next((a for a, e in enumerate(it.D) if e is it.free[0][0]), None); mv.append(dict(k=k, legs=legs, seat=sorted(seat), before=it.watch.get(a)))
        steps.append(dict(ks=list(ks), moves=mv, status=status, note=note)); left.difference_update(ks)
    while left:
        if time.time() - w.pairs.t > 45: w.pairs.save()
        if time.time() - t0 > 30: log(f"    {where}: {len(left)} of {len(items)} left, {w.pairs.tested} tests, last out: {items[steps[-1]['ks'][0]].name if steps else '-'}"); t0 = time.time()
        if len(left) == 1: k = next(iter(left)); steps.append(dict(ks=[k], moves=[dict(k=k, legs=[], seat=[])], status="base", note="")); left.clear(); break
        Q = [k for k in sorted(left) if items[k].free is None and any(items[k].watch.get(a) not in left for a in range(len(items[k].D)))]; list(ex.map(look, Q) if len(Q) > 3 else map(look, Q)); F = [k for k in left if items[k].free is not None and not (k == base and len(left) > 1)]
        if not F and items[base].free is not None and len(left) > 1: F = [base]
        if not F:
            T = sorted(left - {base}, key=lambda k: -items[k].rank); log(f"    {where}: no straight way out for the {len(left)} left ({', '.join(items[k].name for k in T[:4])}..), trying two legs")
            E0 = any(items[k].elastic for k in left)
            for q in (True,) if E0 or len(left) > 4 else (True, False):
                F = tryall(T, q)
                if F: break
        if F:
            F.sort(key=lambda k: (-items[k].rank, not items[k].fast, vol[k])); st = {}
            for k in F[:120]:
                st[k] = strands(k)
                if not st[k]: break
            k = min(st, key=lambda k: st[k]); f = items[k].fam
            S = [q for q in F if items[q].fam == f and (q == k or bool(nb[q] & left) == (st[k] < 2)) and items[q].rank == items[k].rank and len(items[q].free) == len(items[k].free) and [L for _, L in items[q].free] == [L for _, L in items[k].free]] if items[k].fast or not items[k].unit else [k]
            take(sorted(S), note="" if not st[k] else ("held by the bench until its neighbours are on" if st[k] == 2 else "")); continue
        E = [k for k in left if items[k].elastic]
        if E:                                              # springy things: say so, prove nothing
            k = max(E, key=lambda k: items[k].rank); it = items[k]; B = [(d, w.block(it.G, others(k, left), d, every=True)) for d in it.D[:6]]; d, b = min(B, key=lambda x: len(x[1])); it.free = [(d, None)]
            take([k], "elastic", "springy part: it is squeezed or opened to get past " + ", ".join(sorted({w.m[q[1]]["id"] for q in b})[:4])); continue
        g = group(w, items, left, base, own, ex) if deep and len(left) > 3 else None
        if g:
            ks, d = g; log(f"  {where}: {len(ks)} parts can only leave together: {[items[k].name for k in ks][:6]}"); n = len(items); u = Item(w, [g_ for k in ks for g_ in items[k].G], {}, name=groupname(w, [items[k] for k in ks]), unit_id=f"{where}/set{n}", rank=max(items[k].rank for k in ks)); u.free = [(d, None)]; items.append(u); nb.append(set().union(*[nb[k] for k in ks]) - set(ks)); vol.append(0.)
            for k in ks: own.update({g_: n for g_ in items[k].G}); [nb[q].add(n) for q in nb[k]]
            left.difference_update(ks); left.add(n); sub = plan(w, [items[k].fresh() for k in ks], ex, log, u.unit, deep); take([n]); steps[-1]["sub"] = sub[0]; steps[-1]["subitems"] = sub[2]; fails += sub[1]; continue
        F = tryall(sorted(left - {base}, key=lambda k: -items[k].rank), False) if len(left) > 4 or any(items[k].elastic for k in left) else []
        if F: continue
        V = [k for k in left - {base} if items[k].unit and opener] if deep else []
        if V:                                              # a finished unit is too big to go in whole: put it together in place instead
            cnt = {k: min(len({own[q[1]] for q in w.block(items[k].G, others(k, left), d, every=True)}) for d in items[k].D[:4]) for k in V}; k = min(V, key=lambda k: (cnt[k], -items[k].rank)); new = opener(items[k])
            if new:
                log(f"  {where}: {items[k].name} does not go in whole; putting it together in place"); left.discard(k)
                for it in new:
                    n = len(items); items.append(it); own.update({g: n for g in it.G}); left.add(n); vol.append(float(np.prod(np.ptp(np.concatenate([w.bb[it.G][:, :3], w.bb[it.G][:, 3:]]), axis=0)))); nb.append(set())
                for n in range(len(items) - len(new), len(items)):
                    nb[n] = {own[j] for g in items[n].G for j in w.touch[g] if j in own} - {n}
                    for q in nb[n]: nb[q].add(n)
                continue
        # truly stuck: say who blocks whom, take out the one with the fewest obstacles, carry on
        best = None
        for k in sorted(left - {base}):
            it = items[k]; O = others(k, left)
            for d in it.D[:12]:
                b = w.block(it.G, O, d, every=True); n = len({own[q[1]] for q in b})
                if best is None or (n, -items[k].rank) < best[0]: best = ((n, -items[k].rank), k, d, b)
        _, k, d, b = best; it = items[k]; it.free = [(d, None)]; O = others(k, left); W = {}
        for e in (X, -X, radial(w.bb[it.G].reshape(-1, 2, 3).mean((0, 1)))):
            if e is not None: W["%+.2f %+.2f %+.2f" % tuple(e)] = [dict(moving=w.m[q[0]]["id"], blocked_by=w.m[q[1]]["id"], after_mm=round(q[2], 1)) for q in sorted(w.block(it.G, O, e, every=True), key=lambda q: q[2])[:8]]
        fails.append(dict(where=where, parts=[w.m[g]["id"] for g in it.G][:12], name=it.name, module=w.m[it.G[0]]["module"], best_direction=[round(float(x), 3) for x in d], blockers=[dict(moving=w.m[q[0]]["id"], blocked_by=w.m[q[1]]["id"], after_mm=round(q[2], 1)) for q in sorted(b, key=lambda q: q[2])[:12]], other_directions=W, still_there=len(left)))
        log(f"  {where}: STUCK {it.name}: {fails[-1]['blockers'][:3]}"); take([k], "failed", "no free way in; blocked by " + ", ".join(sorted({q["blocked_by"] for q in fails[-1]["blockers"]})[:5]))
    steps.reverse(); return steps, fails, items
def group(w, items, left, base, own, ex):
    """Smallest set of parts that can leave together along one line (strongly connected parts of the 'is blocked by' graph)."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    L = sorted(left); ix = {k: a for a, k in enumerate(L)}; D = [X, -X]; best = None
    for k in L: D += items[k].D[:3]
    c = collections.Counter(tuple(np.round(d, 2) + 0.) for d in D); D = [unit(d) for d, _ in c.most_common(10)]
    for d in D:
        def row(k): return [(ix[k], ix[own[q[1]]]) for q in w.block(items[k].G, [g for q in L if q != k for g in items[q].G], d, every=True)]
        E = [e for r in ex.map(row, L) for e in r]
        if not E: continue
        a, b = np.array(E).T; n, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(L), len(L))), True, "strong"); out = set(lab[a[lab[a] != lab[b]]])
        for q in range(n):
            if q in out: continue
            S = [L[x] for x in np.flatnonzero(lab == q)]
            if base in S or len(S) < 2 or len(S) == len(L): continue
            if best is None or len(S) < len(best[0]): best = (S, d)
        if best and len(best[0]) <= 4: break
    return best

# ---------- bench units
UNITS = [          # (module, plain name of the unit, regex of its part ids; (groups) tell copies apart). A unit whose parts all lie inside another one is built first and goes into it as one piece.
 ("core", "Compressor and turbine", r"core_(?!inlet_bolt).*"), ("core", "Compressor and turbine rotor", r"core_(shaft|front_nut|rotor_blades.*|disc.*|tie_.*|comp_nut|speed_wheel|rear_nut)"),
 ("core", "Compressor casing, upper half", r"core_(tip_ring_\d+_upper|vanes_\d+_upper|case_upper)"), ("core", "Compressor casing, lower half", r"core_(tip_ring_\d+_lower|vanes_\d+_lower|case_lower)"),
 ("core", "Front bearing", r"core_front_bearing_.*"), ("core", "Thrust bearing", r"core_thrust_bearing_.*"), ("core", "Rear bearing", r"core_rear_bearing_.*"),
 ("pumps", "Hydrogen pump", r"pumps_h2_(?!bracket_bolt|clamp).*"), ("pumps", "Oxygen pump", r"pumps_(lox|o2|ox)_(?!bracket_bolt|clamp).*"), ("pumps", "Helium circulator", r"pumps_(circ|he|hec)_(?!bracket_bolt|clamp).*"),
 ("pumps", "Bearing", r"pumps_(\w+?)_(front|rear|mid)_brg_.*"),
 ("heat", "Exchanger A", r"heat_hxa_(?!padbolt|strutc).*"), ("heat", "Exchanger B", r"heat_hxb_(?!padbolt|strutc).*"), ("heat", "Helium heater", r"heat_htr_(?!padbolt|strutc).*"),
 ("chambers", "Rocket chamber", r"chambers_(?:body|dome|posts|dist|face|igtube|igniter|damper|liner|jacket|collector|coldring|skirt|band|psensor|tsensor|line|coolclip|gasket)_(\d+)"),
 ("thrust", "Thrust strut", r"thrust_strut_(?:tube|sleeve|rodend|ball|eye|foot|frontpin)_(\d+)"), ("thrust", "Core link", r"thrust_link_(?:eye|rod)_(\d+)"), ("thrust", "Plug nozzle", r"thrust_plug_(?!bolt).*"),
 ("bypass", "Bypass burner", r"byp_(\d+)_(?!bolt|support_bolt|seal|support_strap).*"),
 ("cooler", "Cooler drum", r"cool_(module_.*|front_plate|mid_plate.*|rear_plate|rod.*)"),
 ("intake", "Movable spike", r"intake_(spike_(tip|cone.*|shoulder|frame.*|aft_bulkhead|sleeve)|tip_.*|front_bush|rear_bush|push_tube|drive_locknut|ball_nut)"),
 ("lines", "Fuel valve", r"lines_fuel_valve_.*"), ("lines", "Oxygen valve", r"lines_lox_valve_.*"), ("lines", "Trim valve", r"lines_trim_.*"), ("lines", "Tank valve", r"lines_(h2|lox)_inlet_.*"), ("lines", "Air pipe", r"lines_air_(\d+)_.*"),
]
ALWAYS = [         # bigger units, added whatever the builders wrote; their own bench units become pieces of these
 ("core", "Compressor and turbine", r"core_(?!inlet_bolt).*"),
 ("pumps", "Hydrogen pump", r"pumps_h2_(?!bracket|clamp|link|band|trunnion).*"), ("pumps", "Oxygen pump", r"pumps_lox_(?!bracket|clamp|link|band|trunnion).*"), ("pumps", "Helium circulator", r"pumps_circ_(?!bracket|clamp|link|band|trunnion).*"),
 ("pumps", "Hydrogen pump front bearing", r"pumps_h2_front_brg_.*"), ("pumps", "Hydrogen pump rear bearing", r"pumps_h2_rear_brg_.*"), ("pumps", "Oxygen pump front bearing", r"pumps_lox_front_brg_.*"), ("pumps", "Oxygen pump middle bearing", r"pumps_lox_mid_brg_.*"), ("pumps", "Oxygen pump rear bearing", r"pumps_lox_rear_brg_.*"),
 ("pumps", "Circulator front bearing", r"pumps_circ_front_brg_.*"), ("pumps", "Circulator rear bearing", r"pumps_circ_rear_brg_.*"), ("pumps", "Circulator motor rotor", r"pumps_circ_(shaft|magnet.*|end_ring.*)"),
 ("heat", "Exchanger A", r"heat_hxa_(?!padbolt|strutc|aframe|trunnion|band|link).*"), ("heat", "Exchanger B", r"heat_hxb_(?!padbolt|strutc|aframe|trunnion|band|link).*"), ("heat", "Helium heater", r"heat_htr_(?!padbolt|strutc|aframe|trunnion|band|link).*"),
 ("thrust", "Thrust ring with plug", r"thrust_(ring|plug_.*)"), ("thrust", "Plug", r"thrust_plug_(?!bolt).*"), ("bypass", "Bypass burner with its duct", r"byp_(\d+)_(?!bolt|support_bolt|seal).*"),
 ("small", "Control box A", r"small_ctrl_a_(?!mount_bolt).*"), ("small", "Control box B", r"small_ctrl_b_(?!mount_bolt).*"), ("small", "Power box", r"small_power_(?!mount_bolt).*"), ("small", "Valve driver box", r"small_driver_(?!mount_bolt).*"),
]
IGNORE = {"pumps": None, "thrust": {"thrust block", "plug"}}          # builders' bench names that do not describe one unit (None = all of them)
slug = lambda t: re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
def make_units(w, H, mods):
    """Bench units from the table and from the builders' bench names; copies named by a builder are told apart by which parts touch each other."""
    B = collections.OrderedDict(); byb = collections.OrderedDict(); out = []; told = {p["module"] for p in w.m if H.get(p["id"], {}).get("bench")}      # where the builder named the bench units, his names count
    for i, p in enumerate(w.m):
        if p["module"] not in mods: continue
        for mod, n, rg in ALWAYS + [u for u in UNITS if u[0] not in told and u[1] not in {a[1] for a in ALWAYS}]:
            if mod == p["module"]:
                m = re.fullmatch(rg, p["id"])
                if m and m.re.groups and not n.startswith(("Movable", "Cooler", "Compressor")): B.setdefault((mod, n, " ".join(g for g in m.groups() if g)), []).append(i)
                elif m: B.setdefault((mod, n, ""), []).append(i)
        h = H.get(p["id"], {}).get("bench")
        if h and not (p["module"] in IGNORE and (IGNORE[p["module"]] is None or h in IGNORE[p["module"]])): byb.setdefault((p["module"], h), []).append(i)
    for (mod, name, tag), G in B.items():
        if len(G) > 1: out.append(dict(module=mod, name=f"{name} {tag}".strip(), id=f"{mod}/{slug(name + ' ' + tag)}", parts=G))
    for (mod, name), G in byb.items():
        S = set(G); comps = []
        while S:
            a = [S.pop()]; c = set(a)
            while a:
                for q in w.touch[a.pop()]:
                    if q in S: S.discard(q); c.add(q); a.append(q)
            comps.append(sorted(c))
        comps = sorted([c for c in comps if len(c) > 1])
        for n, c in enumerate(comps):
            t = "" if len(comps) == 1 else f" {n + 1}"; out.append(dict(module=mod, name=name + t, id=f"{mod}/{slug(name + t)}", parts=c))
    out.sort(key=lambda u: -len(u["parts"])); good = []
    for u in out:                                          # keep a clean tree: inside another unit, or apart from it
        S = set(u["parts"])
        for v in good:
            V = set(v["parts"])
            if S & V and not S <= V: S -= V
        if len(S) < 2 or any(S == set(v["parts"]) for v in good): continue
        u["parts"] = sorted(S); pa = [v for v in good if S <= set(v["parts"])]; u["into"] = min(pa, key=lambda v: len(v["parts"]))["id"] if pa else ""; good.append(u)
    return good[::-1]                                      # small ones first
def rank_of(w, i, H, mods=RANK):
    p = w.m[i]; o = H.get(p["id"], {}).get("order"); m = mods.index(p["module"]) if p["module"] in mods else len(mods)
    return m * 1000. + (float(o) if isinstance(o, (int, float)) else 500.)
def solve(w, H, mods, ex, log=print):
    """Every bench unit on its own, then everything in `mods` together. Returns a tree."""
    if w.touch is None: w.contacts(ex)
    U = make_units(w, H, mods); T = dict(units=[], fails=[]); med = lambda G: float(np.median([rank_of(w, i, H) for i in G]))
    def content(G, uid): sub = [u for u in U if u["into"] == uid and set(u["parts"]) <= set(G)]; ins = {i for u in sub for i in u["parts"]}; return [Item(w, u["parts"], H, u["name"], u["id"], rank=med(u["parts"])) for u in sub] + [Item(w, [i], H, rank=rank_of(w, i, H)) for i in G if i not in ins]
    def opener(it):
        u = next((u for u in U if u["id"] == it.unit), None)
        if u is None: return None
        T["opened"].append(u["id"]); T["fails"] = [f for f in T["fails"] if f["where"] != u["id"]]; return content(u["parts"], u["id"])
    T["opened"] = []
    for u in U:
        t = time.time(); st, f, its = plan(w, content(u["parts"], u["id"]), ex, log, u["id"], opener=opener); T["units"].append(dict(u, steps=st, items=its)); T["fails"] += f
        if time.time() - t > 3 or f: log(f"  unit {u['id']}: {len(u['parts'])} parts, {len(st)} steps, {len(f)} stuck, {time.time() - t:.0f}s")
    G = [i for i, p in enumerate(w.m) if p["module"] in mods]; st, f, its = plan(w, content(G, ""), ex, log, "engine" if len(mods) > 1 else mods[0], opener=opener); T.update(steps=st, items=its); T["fails"] += f; w.pairs.save(); return T

def text(w, T, out):
    def show(st, its, ind):
        for s in st:
            m = s["moves"][0]; out.append(f"{ind}{s['status']:8s} {len(s['ks'])} x {its[s['ks'][0]].name} | " + " then ".join(f"{np.round(d, 2).tolist()} {L:.0f} mm" for d, L in m["legs"][::-1]) + " | on " + ", ".join(w.m[g]["id"] for g in m["seat"][:3]) + (" | " + s["note"] if s["note"] else ""))
            if "sub" in s: show(s["sub"], s["subitems"], ind + "      ")
    done = set()
    for u in T["units"]:
        k = re.sub(r"\d+", "", u["id"])
        if k in done and not any(f["where"].startswith(u["id"]) for f in T["fails"]): continue
        done.add(k); out.append(f"UNIT {u['id']} ({len(u['parts'])} parts) into {u['into'] or 'the engine'}"); show(u["steps"], u["items"], "    ")
    out.append("TOGETHER"); show(T["steps"], T["items"], "    "); return out

# ---------- output: one flat, numbered list of steps
def low(n): return n if len(n) > 1 and (n[1].isupper() or n[1] == "2") else n[0].lower() + n[1:]
def plural(n): return n if n.endswith("s") else n[:-1] + "ies" if n.endswith("y") and n[-2] not in "aeiou" else n + "es" if n.endswith(("ch", "sh", "x")) else n + "s"
def flatten(w, T):
    S = []; A = []; ids = lambda G: [w.m[g]["id"] for g in G]; units = {u["id"]: u for u in T["units"]}; tpl = {}
    def emit(steps, items, aid, aname, into, repeat):
        at = {}; mine = []; me = dict(id=aid, name=aname, into=into, repeat_of=repeat); base = tpl.get(re.sub(r"\d+", "#", aid)) if repeat else None
        for q, s in enumerate(steps):
            it = [items[k] for k in s["ks"]]
            for u in it:
                if u.unit in units: v = units[u.unit]; kk = re.sub(r"\d+", "#", u.unit); emit(v["steps"], v["items"], u.unit, u.name, aid, tpl[kk][0] if kk in tpl and len(tpl[kk][1]) == len(v["steps"]) else "")
                elif "sub" in s: emit(s["sub"], s["subitems"], u.unit, u.name, aid, "")
            n = len(S) + 1; name = plain(it[0].name) if not it[0].unit else it[0].name; c = len(it); title = f"Start with the {low(name)}" if s["status"] == "base" else f"Fit the finished {low(name)}" if it[0].unit else f"Put in the {c} {plural(low(name))}" if c > 1 and it[0].fast else f"Fit the {c} {plural(low(name))}" if c > 1 else f"Fit the {low(it[0].name)}"
            need = {at[g] for m in s["moves"] for g in m["seat"] if g in at} | {at[g] for k in s["ks"] for g in blk.get((aid, k), ()) if g in at} | {last[u.unit] for u in it if u.unit in last}
            mv = []
            for m in s["moves"]: mv.append(dict(parts=ids(items[m["k"]].G), legs=[dict(comes_from=[round(float(x), 5) + 0. for x in d], mm=round(float(L), 2)) for d, L in m["legs"][::-1]], start_offset=[round(float(x), 2) + 0. for x in sum((d * L for d, L in m["legs"]), np.zeros(3))]))
            S.append(dict(step=n, title=title, joins=aid, joins_name=aname, unit=it[0].unit or "", parts=[p for m in mv for p in m["parts"]], moves=mv, seats_on=sorted({w.m[g]["id"] for m in s["moves"] for g in m["seat"]}), needs=sorted(need), status=s["status"], note=s["note"]))
            for m in s["moves"]:
                for g in items[m["k"]].G: at[g] = n
                if m.get("before") is not None: blk[aid, m["before"]].append(items[m["k"]].G[0])
            mine.append(n)
        last[aid] = mine[-1] if mine else 0; k = re.sub(r"\d+", "#", aid); tpl.setdefault(k, (aid, mine)); me["steps"] = mine; A.append(me)
    blk = collections.defaultdict(list); last = {}; emit(T["steps"], T["items"], "engine", "The engine", "", ""); by = {}; cov = {p["id"] for p in w.m if p["cover"]}
    for s in S: by.setdefault(s["joins"], []).append(s)
    for L in by.values():
        off = cov & {p for s in L for p in s["parts"] if not s["unit"]}
        for s in L: off -= set(s["parts"]); s["still_off"] = sorted(off)[:30]
    return dict(steps=S, assemblies=A)
def prove(w, out, ex, log=print, samples=400):
    """Second, separate pass: reads the finished list only, puts the parts together in that order and tests every leg against everything already fitted (all fine columns, turned grid, own memory);
    then compares random positions with exact solid intersection volumes."""
    import random; by = collections.defaultdict(list); bad = []; n = 0; S = out["steps"]; jobs = []
    for s in S:
        F = by[s["joins"]]; step = [w.id[p] for p in s["parts"]]
        for m in s["moves"]:
            G = [w.id[p] for p in m["parts"]]; g = set(G); O = F + [q for q in step if q not in g]; off = np.zeros(3)
            for l in m["legs"][::-1]:
                d = unit(l["comes_from"]); P = w.near(G, O, d, off, l["mm"]) if O else []; jobs += [(s["step"], a, b, d, off.copy(), l["mm"]) for a, b in P]; off = off + d * l["mm"]
        F += step
    def one(j): n_, a, b, d, off, L = j; return K.first_block(w.pair(a, b, d, off, True)[1], 1, L)
    hit = collections.defaultdict(list); log(f"proof: {len(jobs)} part pairs on {len(S)} steps")
    for q in range(0, len(jobs), 2000):
        for j, r in zip(jobs[q:q + 2000], ex.map(one, jobs[q:q + 2000])):
            if r is not None: hit[j[0]].append((w.m[j[1]]["id"], w.m[j[2]]["id"], round(r, 1)))
        if time.time() - w.pairs.t > 60: w.pairs.save()
    from manifold3d import Manifold, Mesh; rnd = random.Random(7); worst = (0., ""); tested = 0; so = {s["step"]: s["status"] for s in S}; close = [j for j in jobs if so[j[0]] in ("proven", "base")]; sm = {}
    def sol(i):
        k = w.key[i]
        if k not in sm: q = w.pr[k]; sm[k] = Manifold(Mesh(q["v"].astype(np.float32), q["f"].astype(np.uint32)))
        return sm[k].transform(w.M[i][:3, :4])
    disagree = []
    for j in (rnd.sample(close, samples) if len(close) > samples else close):
        _, a, b, d, off, L = j; A_, B_ = sol(a), sol(b); p0 = w.fit.get(tuple(sorted((a, b))), 0.)
        for t in (rnd.uniform(0, 3), rnd.uniform(0, min(L, 40)), rnd.uniform(0, L), rnd.uniform(0, L)):
            v = (A_.translate(tuple(off + d * min(t, L))) ^ B_).volume(); tested += 1; worst = max(worst, (v, f"{w.m[a]['id']} past {w.m[b]['id']}"))
            if v > max(K.TOL * 1.1, 1.1 * p0) and not hit.get(j[0]): disagree.append((j[0], w.m[a]["id"], w.m[b]["id"], round(v, 2)))
    w.pairs.save(); return dict(pairs=len(jobs), hits={k: v[:8] for k, v in hit.items()}, exact_positions=tested, exact_worst_mm3=round(worst[0], 3), exact_worst_pair=worst[1], exact_disagreements=disagree[:20])

COVERS = ["Every distance along every leg of every proven step is tested at once, against every part already fitted in the same assembly (and against the other parts of the same step, already in place).",
 "Limit: an overlap of more than 2 mm3 at any distance is a collision (the limit of tools/check.py); so is a core of 0.8 mm width of one part going through another, even when the volume is smaller.",
 "Columns are 0.2 mm wide on small parts and at most 0.35 mm on the largest; along the travel the test is continuous, so nothing is jumped over.",
 "A bench unit is tested once inside (its own steps) and once as one rigid piece on its way into the engine.", "The finished list is read back and tested a second time with a turned column grid and its own memory; random positions are compared with exact solid intersection volumes."]
NOT_COVERED = ["Springy parts (snap rings, seals, springs, wires, cables, clips): they are squeezed, opened or bent to go in. If such a part has no rigid way in, its step is marked 'elastic' and is not proven.",
 "Threads: bolts and nuts are smooth shapes here and travel straight; turning, tightening and lockwire are not shown.", "Room for tools and hands, the weight of parts, stands and lifting gear, and the order of tightening.",
 "Tight fits, heating or cooling parts to join them, welding and brazing: a joint only has to be geometrically free (2 mm3).", "Shapes thinner than about 0.2 mm across the direction of travel can fall between two columns.",
 "Parts that have to be turned while they go in (none is needed for a proven step)."]
def run_engine(mods=None, proof=True):
    t = time.time(); say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True); P = solids.metas(mods); mods = sorted({p["module"] for p in P}, key=lambda m: (RANK.index(m) if m in RANK else 99)); stamp = {m: time.strftime("%H:%M:%S", time.gmtime(os.path.getmtime(f"{solids.C}/{m}/meta.json"))) for m in mods}
    with ThreadPoolExecutor(THREADS) as ex:
        w = World(P); H, bad = hints(w.m); say(w.n, "parts in", mods, len(H), "with hints", bad); T = solve(w, H, mods, ex, say); open(f"{SCR}/engine.txt", "w").write("\n".join(text(w, T, []))); save_fails("engine", w, T); out = flatten(w, T)
        t1 = time.time(); pr = None
        if proof: w2 = World(P, Pairs("proof"), turn=.3); w2.touch = w.touch; pr = prove(w2, out, ex, say)
    C = collections.Counter(s["status"] for s in out["steps"]); n = collections.Counter(p for s in out["steps"] if not s["unit"] for p in s["parts"]); lost = [p["id"] for p in P if n[p["id"]] != 1]
    for s in out["steps"]:
        if pr and s["step"] in pr["hits"] and s["status"] in ("proven", "base"): s["status"] = "failed"; s["note"] = (s["note"] + " second test: " + ", ".join(sorted({h[1] for h in pr["hits"][s["step"]]}))[:300]).strip()
    C = collections.Counter(s["status"] for s in out["steps"]); fit = [dict(a=w.m[a]["id"], b=w.m[b]["id"], mm3=v) for (a, b), v in w.fit.items()]
    head = dict(units="mm", axes="engine axis +X (exhaust); y = r cos t, z = r sin t", how_to_play="Every assembly is put together at its final place in the engine. For each step the moves happen from start_offset to zero along legs in the listed order; comes_from is the direction a leg comes from (travel is the opposite way), mm its length. Units are finished before the step that fits them. Steps of an assembly with repeat_of may be played at the same time as the one they repeat.", built_from=stamp, parts=w.n)
    json.dump(dict(head, **out), open(f"{R}/out/assembly.json", "w"), separators=(",", ":"))
    st = json.load(open(SCR + "/selftest.json")) if os.path.exists(SCR + "/selftest.json") else []
    rep = dict(passed=not T["fails"] and not C["failed"] and not lost and bool(pr) and not pr["exact_disagreements"], parts=w.n, steps=len(out["steps"]), assemblies=len(out["assemblies"]), by_status=dict(C), parts_not_exactly_once=lost, failed_steps=[dict(step=s["step"], title=s["title"], parts=s["parts"][:12], note=s["note"]) for s in out["steps"] if s["status"] == "failed"],
        elastic_steps=[dict(step=s["step"], title=s["title"], parts=s["parts"][:12], note=s["note"]) for s in out["steps"] if s["status"] == "elastic"], blockers=T["fails"], units_put_together_in_place=T["opened"], overlaps_when_fitted=fit, second_test={k: v for k, v in (pr or {}).items() if k != "hits"}, two_leg_steps=sum(any(len(m["legs"]) > 1 for m in s["moves"]) for s in out["steps"]), covers=COVERS, does_not_cover=NOT_COVERED, self_test=st, built_from=stamp, pair_tests=w.pairs.tested, remembered=w.pairs.hits, seconds=round(time.time() - t))
    json.dump(rep, open(f"{R}/checks/assembly_report.json", "w"), indent=1); say("engine done", dict(C), len(T["fails"]), "stuck", len(lost), "lost", {k: v for k, v in (pr or {}).items() if k != "hits"}, round(time.time() - t), "s"); return rep

def remedy(f):
    D = f["other_directions"]; first = {}
    for d, b in D.items():
        if b: first[d] = b[0]["blocked_by"]
    v = list(first.values()); n = f["name"].lower(); fwd, aft = first.get("+1.00 +0.00 +0.00"), first.get("-1.00 +0.00 +0.00") or first.get("-1.00 -0.00 -0.00"); all_ = {b["blocked_by"] for L in D.values() for b in L}
    if re.search(r"ball|roll", n): return "Leave one shoulder off one bearing ring (so the ring slides over the balls from one end), or split the outer ring into two rings side by side; the cage needs open pockets on one side."
    if fwd and fwd == aft: return f"`{fwd}` closes both ends round it: split `{fwd}` into two halves along the axis, or make one end wall a separate bolted ring."
    if fwd and aft: return f"It is held between `{fwd}` (towards +X) and `{aft}` (towards -X). Make one of the two a separate ring or cover that goes on afterwards, or split it so that it comes in from the side."
    return f"Open a slot or split `{(v or sorted(all_) or ['the neighbour'])[0]}` so that this part has one straight way in."
def write_blockers():
    M = collections.OrderedDict(); note = {}
    for f in sorted(glob.glob(f"{SCR}/fails_*.json")): q = json.load(open(f)); M[q["module"]] = q
    L = ["# Parts that cannot get in", "", "Written by tools/assembly.py (python3 tools/assembly.py <module> tests your own module again). A part is listed when no straight way in and no way with two straight legs exists past what is already there.", "Distances: how far the finished part can move before it meets the blocker. The listed remedy is a suggestion from the pattern of blockers, not a rule.", ""]
    for m, q in M.items():
        L += [f"## {m}" + (f"  ({len(q['fails'])} stuck, tested {q['when']})"), ""]
        if not q["fails"]: L += ["Everything goes in.", ""]
        seen = {}
        for f in q["fails"]:
            k = (re.sub(r"\d+", "#", f["parts"][0]), tuple(sorted({re.sub(r"\d+", "#", b["blocked_by"]) for b in f["blockers"]})))
            if k in seen: seen[k][1] += 1; continue
            seen[k] = [f, 1]
        for f, n in seen.values():
            L += [f"- **{f['name']}** (`{f['parts'][0]}`" + (f" and {len(f['parts']) - 1} more parts moving with it" if len(f["parts"]) > 1 else "") + (f"; the same for {n - 1} similar" if n > 1 else "") + f"), while building {f['where']}"]
            for d, b in f["other_directions"].items(): L.append(f"  - towards ({d}): " + ("; ".join(f"`{x['moving']}` meets `{x['blocked_by']}` after {x['after_mm']} mm" if x["moving"] != f["parts"][0] else f"meets `{x['blocked_by']}` after {x['after_mm']} mm" for x in b[:4]) or "free"))
            L.append(f"  - best way found is towards {f['best_direction']}: blocked by " + ", ".join(sorted({'`' + b['blocked_by'] + '`' for b in f["blockers"]})[:6])); L.append("  - remedy: " + remedy(f))
        if q.get("fit"): L += ["", "Overlaps above 2 mm3 in the finished position (tools/check.py matters, they disturb this proof): " + "; ".join(f"`{x['a']}` / `{x['b']}` {x['mm3']} mm3" for x in q["fit"][:12])]
        L.append("")
    open(f"{R}/checks/assembly_blockers.md", "w").write("\n".join(L))
def save_fails(name, w, T): json.dump(dict(module=name, when=time.strftime("%H:%M UTC", time.gmtime()), fails=T["fails"], fit=[dict(a=w.m[a]["id"], b=w.m[b]["id"], mm3=v) for (a, b), v in w.fit.items()]), open(f"{SCR}/fails_{name}.json", "w"), indent=1); write_blockers()
def run_module(mod):
    t = time.time(); say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
    with ThreadPoolExecutor(THREADS) as ex:
        w = World(solids.metas([mod]), Pairs(mod)); H, bad = hints(w.m); say(mod, w.n, "parts,", len(H), "with hints", bad); T = solve(w, H, [mod], ex, say)
    o = text(w, T, []); fit = [dict(a=w.m[a]["id"], b=w.m[b]["id"], mm3=v) for (a, b), v in w.fit.items()]
    open(f"{SCR}/{mod}.txt", "w").write("\n".join(o)); save_fails(mod, w, T)
    say(mod, "done:", len(T["fails"]), "stuck;", len(fit), "overlap already when fitted;", w.pairs.tested, "tests,", w.pairs.hits, "remembered,", round(time.time() - t), "s"); return T

# ---------- self-test
def fake(name, solid, M=None, mod="test"):
    q = solid.to_mesh(); f = f"s{len(solids._P)}"; solids._P[mod, f] = dict(v=np.asarray(q.vert_properties)[:, :3].astype(np.float64), f=np.asarray(q.tri_verts).astype(np.uint32)); M = np.eye(4) if M is None else M
    v = solids._P[mod, f]["v"] @ M[:3, :3].T + M[:3, 3]; return dict(id=name, name=name, module=mod, proto=f, M=M.tolist(), bbox=[*v.min(0), *v.max(0)], tris=q.tri_verts.shape[0], material="", cover=False, group="", touches_declared=[])
def selftest():
    from cad import box, tube, cyl, cut, U, sphere, bolt, flange, rev, put, rx, shift; res = []; big = lambda s: box((-500, -500, -500), (500, 500, 0)) if s < 0 else box((-500, -500, 0), (500, 500, 500))
    can = cut(cyl(50, 0, 100, 48), cyl(45, 5, 95, 48), cyl(10, -1, 101, 24)); rotor = U(cyl(9.5, -20, 120, 24), cyl(40, 30, 70, 48)); fl = flange(20, 40, 8, 32, 6, 6.6); B = [fake(f"bolt_{k}", bolt(6, 14), rx(60 * k) @ shift(8, 32)) for k in range(6)]
    slot = cut(box((0, 0, 0), (60, 40, 30)), box((10, 10, -1), (50, 30, 12)), box((30, 10, 5), (61, 30, 12.001)), box((10, 10, 5), (61, 30, 12.001))); slot = cut(box((0, 0, 0), (60, 40, 30)), box((10, 5, 10), (40, 35, 20)), box((10, 10, 19), (20, 30, 31))); key = box((11, 11, 10), (19, 29, 19.5))
    pocket = cut(box((0, 0, 0), (40, 40, 40)), box((10, 10, 20), (30, 30, 41)), box((29, 10, 20), (35, 30, 30))); hook = U(box((15, 12, 20), (28, 28, 60)), box((27, 12, 20), (34, 28, 28)))
    race = rev([(-8, 14), (8, 14), (8, 17), (4, 17), (0, 15), (-4, 17), (-8, 17)][::1], 48); race_o = rev([(-8, 27), (8, 27), (8, 23), (4, 23), (0, 25), (-4, 23), (-8, 23)][::-1], 48)
    cases = [("rotor in a casing made of two halves", [fake("casing_lower", can ^ big(-1)), fake("casing_upper", can ^ big(1)), fake("rotor", rotor)], 0), ("rotor trapped in a one-piece casing", [fake("casing", can), fake("rotor", rotor)], 1),
      ("ring held by six bolts", [fake("plate", cut(cyl(45, -12, 0, 48), [cyl(3, -13, 1, 12).transform((rx(60 * k) @ shift(0, 32))[:3, :4]) for k in range(6)], cyl(20, -13, 1, 36))), fake("ring", fl)] + B, 0),
      ("ball trapped between two deep-grooved rings", [fake("inner_ring", race), fake("outer_ring", race_o)] + [fake(f"ball_{k}", sphere(4.7, 24), rx(120 * k) @ shift(0, 20)) for k in range(3)], 1),
      ("hook that must go in along two legs", [fake("block", pocket), fake("hook", hook)], 0), ("rod behind a foil 0.3 mm thick, box open only through the foil", [fake("box_with_foil", cut(box((0, -20, -20), (60, 20, 20)), box((5, -15, -15), (59.7, 15, 15)))), fake("rod", cyl(1.0, 5, 40, 12))], 1),
      ("pin captive in a sliding block: they leave as a pair", [fake("rail", cut(box((0, 0, 0), (200, 40, 40)), box((-1, 10, 10), (201, 30, 41)))), fake("slider", cut(box((80, 10, 10), (120, 30, 30)), cyl(3, -11, 11, 12).transform((shift(100, 20, 20) @ np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]]))[:3, :4]))), fake("cross_pin_x", cyl(3, -10, 10, 12), shift(100, 20, 20) @ np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]]))], 0)]
    with ThreadPoolExecutor(THREADS) as ex:
        for name, P, want in cases:
            w = World(P, Pairs("proof_selftest")); w.contacts(ex); T = dict(units=[], fails=[]); st, f, its = plan(w, [Item(w, [i], {}) for i in range(w.n)], ex, lambda *a: None, "selftest"); T.update(steps=st, items=its, fails=f); out = flatten(w, T); pr = prove(w, out, ex, lambda *a: None)
            ok = (len(f) > 0) == bool(want) and (bool(pr["hits"]) == bool(want)) and not pr["exact_disagreements"]; res.append(dict(case=name, must_fail=bool(want), found_stuck=len(f), second_pass_collisions=sum(map(len, pr["hits"].values())), exact_positions=pr["exact_positions"], passed=ok)); print("ok " if ok else "BAD", name, "|", " > ".join(f"{s['title']} {[(l['comes_from'], l['mm']) for l in s['moves'][0]['legs']]}" for s in out["steps"]), f[0]["blockers"][:2] if f else "", pr["exact_disagreements"][:2])
    # the sweep against exact booleans on random shapes
    rnd = np.random.default_rng(3); worst = 0.
    for _ in range(40):
        a, b = [put(U(cyl(rnd.uniform(3, 12), -10, 10, 24), box((-4, -15, -3), (4, 15, 3))), rx(rnd.uniform(0, 360)) @ shift(*rnd.uniform(-8, 8, 3))) for _ in (0, 1)]; d = unit(rnd.normal(size=3)); P = [fake("a", a), fake("b", b)]; va, vb = [solids._P["test", p["proto"]] for p in P]; iv, v0, h = K.profile(va["v"], va["f"], vb["v"], vb["f"], d)
        for s in rnd.uniform(-40, 40, 12):
            v = (a.translate(tuple(d * s)) ^ b).volume(); q = any(x0 - .1 <= s <= x1 + .1 for x0, x1 in iv)
            if v > 2.2 and v > 1.08 * v0 and not q: worst = max(worst, v)
    print("largest exact overlap the sweep called free:", round(worst, 2), "mm3"); res.append(dict(case="480 random positions: sweep against exact volumes", largest_missed_mm3=round(worst, 2), passed=worst == 0)); json.dump(res, open(f"{SCR}/selftest.json", "w"), indent=1); return res
if __name__ == "__main__":
    A = sys.argv[1:] or ["engine"]
    for m in A:
        if m == "selftest": r = selftest(); print("self-test", "passed" if all(q["passed"] for q in r) else "FAILED")
        elif m == "engine": run_engine()
        else: run_module(m)
