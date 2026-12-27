"""python tools/check.py <module> [neighbour modules ... | all]   build <module>, then test it against itself and the neighbours already in out/_cache:
closed single solids, overlaps (exact boolean volume), declared contacts that are not real, parts that touch nothing. Overlap limit 2 mm3; touch limit 0.08 mm."""
import sys, os, json, time, itertools, collections
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np, solids
from concurrent.futures import ThreadPoolExecutor
OVER, TOUCH = 2.0, 0.08
def near(items, pad=.15, own=None):
    B = np.array([p["bbox"] for p in items]); o = np.argsort(B[:, 0]); out = []
    for ii, i in enumerate(o):
        for j in o[ii + 1:]:
            if B[j, 0] > B[i, 3] + pad: break
            if own and not (items[i]["module"] in own or items[j]["module"] in own): continue
            if (B[i, 1:3] <= B[j, 4:] + pad).all() and (B[j, 1:3] <= B[i, 4:] + pad).all(): out.append((i, j))
    return out
def pair(a, b):
    try:
        A, B = solids.solid(a, a["tris"] > 60000), solids.solid(b, b["tris"] > 60000); bb = np.array(b["bbox"]); aa = np.array(a["bbox"]); lo, hi = np.maximum(aa[:3], bb[:3]) - 2, np.minimum(aa[3:], bb[3:]) + 2
        if a["tris"] + b["tris"] > 4000:              # only the shared region matters: trim to it, which keeps the test exact and fast
            from manifold3d import Manifold
            q = Manifold.cube(tuple(hi - lo)).translate(tuple(lo)); A, B = A ^ q, B ^ q
            if A.is_empty() or B.is_empty(): return 0.0, 9.0
        v = (A ^ B).volume(); g = 0.0 if v > 1e-2 else A.min_gap(B, 1.0); return float(v), float(g)
    except Exception as e: return None, str(e)[:80]
def contacts(items, own=None, workers=6):
    P = near(items, own=own); [solids.proto(p["module"], p["proto"]) for p in items]
    with ThreadPoolExecutor(workers) as ex: r = list(ex.map(lambda k: pair(items[k[0]], items[k[1]]), P))
    over, gap, err = [], {}, []
    for (i, j), (v, g) in zip(P, r):
        a, b = items[i]["id"], items[j]["id"]
        if v is None: err.append((a, b, g)); continue
        gap[tuple(sorted((a, b)))] = g
        if v > OVER: over.append((a, b, round(v, 1)))
    return dict(pairs=len(P), overlaps=sorted(over, key=lambda x: -x[2]), gap=gap, errors=err, touching={k for k, g in gap.items() if g <= TOUCH})
def loose(items, touching):
    nb = collections.defaultdict(set); [(nb[a].add(b), nb[b].add(a)) for a, b in touching]; left = {p["id"] for p in items}; comps = []
    while left:
        todo = [left.pop()]; c = set(todo)
        while todo:
            for q in nb[todo.pop()]:
                if q in left: left.discard(q); c.add(q); todo.append(q)
        comps.append(c)
    return sorted(comps, key=len, reverse=True), nb
if __name__ == "__main__":
    import buildmod; mod = sys.argv[1]; t = time.time(); S = buildmod.build(mod); print(json.dumps({k: v for k, v in S.items() if k != "bad"})); [print("  BAD", *b) for b in S["bad"][:30]]
    mods = None if "all" in sys.argv[2:] else [mod] + sys.argv[2:]; it = solids.metas(mods); r = contacts(it, own={mod}); own = {p["id"] for p in it if p["module"] == mod}; ids = {p["id"] for p in it}
    print(f"{r['pairs']} pairs tested; {len(r['overlaps'])} overlaps:"); [print("  OVERLAP", *o) for o in r["overlaps"][:40]]; [print("  ERROR", *e) for e in r["errors"][:10]]
    G = [(p["id"], q, r["gap"].get(tuple(sorted((p["id"], q))))) for p in it if p["module"] == mod for q in p["touches_declared"] if q in ids]; G = [g for g in G if g[2] is None or g[2] > TOUCH]; print(f"{len(G)} declared contacts missing"); [print("  GAP", a, b, "over 1 mm" if g is None or g >= 1 else round(g, 3)) for a, b, g in G[:40]]
    comps, nb = loose([p for p in it if p["module"] == mod], {k for k in r["touching"] if k[0] in own and k[1] in own}); print(f"inside {mod}: {len(comps)} connected clusters; largest {len(comps[0])}"); al = [sorted(c)[:4] for c in comps[1:] if not any(n not in own for i in c for n in nb[i])]
    A = [c for c in comps[1:] if not any((i in k) and ((k[0] in own) != (k[1] in own)) for i in c for k in r["touching"] if i in k)]; [print("  LOOSE cluster", len(c), sorted(c)[:5]) for c in A[:25]]
    un = [(p["id"], q) for p in it if p["module"] == mod for q in p["touches_declared"] if q not in ids]; print(f"{len(un)} declared contacts with parts not loaded", un[:4]); print(f"{time.time() - t:.0f}s")
