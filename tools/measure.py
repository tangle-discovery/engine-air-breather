"""Measures finished shapes so that the words can be held against them (used by tools/explain.py). Nothing here changes a part.
shape(module, proto)  -> size, wall thickness samples, openings across the inside, radii, genus (number of through-holes), how full the part is of its own outline
gaps(items)           -> clearance between neighbouring parts up to 1 mm (the same exact test as tools/check.py), kept in run/scratch/explain so that only changed pairs are measured again"""
import sys, os, json, hashlib, pickle, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np, solids, check
from concurrent.futures import ThreadPoolExecutor
S = f"{R}/run/scratch/explain"; os.makedirs(S, exist_ok=True)
def _load(n): 
    try: return pickle.load(open(f"{S}/{n}.pkl", "rb"))
    except Exception: return {}
def _save(n, d):
    d.update({k: v for k, v in _load(n).items() if k not in d})                      # somebody else may have measured in the meantime
    t = f"{S}/{n}.pkl.{os.getpid()}"; pickle.dump(d, open(t, "wb")); os.replace(t, f"{S}/{n}.pkl")
_H = {}; _D = None; _NEW = False
def digest(mod, f):
    """Hash of a shape (the same one tools/pairs.py uses); remembered under file name, date and length, so an unchanged file is not even opened."""
    global _D, _NEW
    if (mod, f) not in _H:
        if _D is None: _D = _load("digests")
        p = f"{solids.C}/{mod}/{f}.npz"; s = os.stat(p); k = (os.path.realpath(p), s.st_mtime_ns, s.st_size)
        if k not in _D: z = solids.proto(mod, f); _D[k] = hashlib.sha1(z["v"].tobytes() + z["f"].tobytes() + (z["lv"].tobytes() if "lv" in z else b"")).hexdigest()[:16]; _NEW = True
        _H[mod, f] = _D[k]
    return _H[mod, f]
def _digests_done():
    global _NEW
    if _NEW: _save("digests", _D); _NEW = False
def _size(v):
    """Length, width, height of the tightest of two boxes: the shape's own axes, or the axes its points spread along."""
    a = np.ptp(v, 0); q = v - v.mean(0); w = np.linalg.svd(q[:: max(1, len(q) // 20000)], full_matrices=False)[2]; b = np.ptp(q @ w.T, 0); s = a if a.prod() <= b.prod() * 1.02 else b
    return sorted((float(x) for x in s), reverse=True)
def _shape(mod, f, N=160):
    from manifold3d import Manifold, Mesh
    z = solids.proto(mod, f); v, t = z["v"].astype(np.float64), z["f"].astype(int); m = Manifold(Mesh(z["v"].astype(np.float32), z["f"].astype(np.uint32))); P = v[t]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); A = np.linalg.norm(n, axis=1) / 2; ok = A > 1e-5; P, n, A = P[ok], n[ok] / (2 * A[ok][:, None]), A[ok]
    g = np.random.default_rng(7); pick = np.r_[g.choice(len(A), N, p=A / A.sum()), g.choice(len(A), N // 2)]; b = g.dirichlet((1, 1, 1), len(pick)); c = (P[pick] * b[:, :, None]).sum(1); d = n[pick]; L = float(np.linalg.norm(np.ptp(v, 0))) + 5
    def ray(o, u):
        try: r = m.ray_cast(tuple(o + u * 1e-3), tuple(o + u * L))
        except Exception: return None
        r = [h.distance * (L - 1e-3) for h in r]; r = [x for x in r if x > 2e-3]; return min(r) + 1e-3 if r else None
    wall = [ray(o, -u) for o, u in zip(c, d)]; void = [ray(o, u) for o, u in zip(c, d)]; hull = m.hull().volume()
    rad = {}                                                      # distinct radii about the shape's own X axis and about the axis through its middle
    for nm, y, zc in (("own", 0., 0.), ("mid", *((v.min(0) + v.max(0)) / 2)[1:])): r = np.hypot(v[:, 1] - y, v[:, 2] - zc); u, k = np.unique(np.round(r, 1), return_counts=True); rad[nm] = [float(x) for x, q in zip(u, k) if q >= 6][:400]
    return dict(size=_size(v), box=[float(x) for x in np.ptp(v, 0)], volume=float(m.volume()), area=float(m.surface_area()), genus=int(m.genus()), fill=float(m.volume() / max(hull, 1e-9)), wall_area=[x for x in wall[:N] if x], wall_face=[x for x in wall[N:] if x], void=[x for x in void if x], void_share=float(np.mean([x is not None for x in void[:N]])), radii=rad, xs=[float(x) for x in np.unique(np.round(v[:, 0], 1))][:600])
def _quick(mod, f):
    """Only the size: used when the time allowed is over. The next run measures the rest."""
    v = solids.proto(mod, f)["v"].astype(np.float64); return dict(size=_size(v), box=[float(x) for x in np.ptp(v, 0)], volume=1.0, area=0.0, genus=0, fill=1.0, wall_area=[], wall_face=[], void=[], void_share=1.0, radii=dict(own=[], mid=[]), xs=[], unmeasured=True)
def shapes(items, workers=4, budget=25.0):
    """Each different shape is measured once and remembered by its hash. budget = seconds allowed for new shapes, simple ones first."""
    t0 = time.time(); C = _load("shapes"); K = {(p["module"], p["proto"]): p for p in items}; [digest(*k) for k in K]; _digests_done(); todo = {}
    for k in sorted(K, key=lambda k: K[k]["tris"]):
        if digest(*k) not in C: todo.setdefault(digest(*k), k)
    def one(k): return _shape(*k) if time.time() - t0 < budget else None
    with ThreadPoolExecutor(workers) as ex:
        for h, r in zip(todo, ex.map(one, todo.values())): C.update({h: r} if r else {})
    if todo: _save("shapes", C)
    return {k: C.get(digest(*k)) or _quick(*k) for k in K}
def gaps(items, workers=4, own=None, budget=20.0):
    """Clearance of every neighbouring pair. Pairs that build.py has already tested come from its own store (out/_build/pairs.json); only new ones are measured here, within the budget (seconds)."""
    import pairs; t0 = time.time(); C = _load("pairgaps")
    for f in (f"{R}/pairs.json", f"{R}/out/_build/pairs.json"):
        try: C.update({k: tuple(v) for k, v in json.load(open(f)).items() if v[0] is not None})
        except (OSError, ValueError): pass
    H = [digest(p["module"], p["proto"]) for p in items]; _digests_done(); M = [np.array(p["M"], float) for p in items]; Mi = [np.linalg.inv(m) for m in M]; key, todo = {}, {}
    for a, b in pairs.near(items):
        if own and not (items[a]["module"] in own or items[b]["module"] in own): continue
        r = Mi[a] @ M[b]; k = H[a] + H[b] + hashlib.sha1((np.round(r[:3, :3], 5) + 0.).tobytes() + (np.round(r[:3, 3], 2) + 0.).tobytes()).hexdigest()[:16]; key[a, b] = k
        if k not in C: todo[k] = (a, b)
    T = sorted(todo.items(), key=lambda q: items[q[1][0]]["tris"] + items[q[1][1]]["tris"])
    def one(q): return check.pair(items[q[1][0]], items[q[1][1]]) if time.time() - t0 < budget else None
    with ThreadPoolExecutor(workers) as ex: new = {q[0]: r for q, r in zip(T, ex.map(one, T)) if r}
    if new: C.update(new); _save("pairgaps", dict(new))
    return {tuple(sorted((items[i]["id"], items[j]["id"]))): C[k] for (i, j), k in key.items() if k in C}, dict(pairs=len(key), known_before=len(set(key.values())) - len(todo), measured_now=len(new), left_out=len(todo) - len(new))
