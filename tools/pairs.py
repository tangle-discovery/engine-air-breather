"""Same answers as check.contacts() for the whole engine, faster: the pair test itself is check.pair (exact boolean volume and smallest gap); this file only avoids doing the same one twice.
Two parts with the same two shapes in the same position relative to each other (all twelve chambers, every bolt in its hole) are tested once, and results are remembered in out/_build/pairs.json under a hash of both shapes and their relative position."""
import os, sys, json, hashlib, multiprocessing as mp
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np, solids, check
def near(items, pad=.15):
    B = np.array([p["bbox"] for p in items]); o = np.argsort(B[:, 0]); S = B[o]; end = np.searchsorted(S[:, 0], S[:, 3] + pad, side="right"); out = []
    for i in range(len(S)):
        q = S[i + 1:end[i]]; k = np.flatnonzero((S[i, 1:3] <= q[:, 4:] + pad).all(1) & (q[:, 1:3] <= S[i, 4:] + pad).all(1)); out += [(int(o[i]), int(o[i + 1 + j])) for j in k]
    return out
_I = None
def _job(L): return [check.pair(_I[a], _I[b]) for a, b in L]
def contacts(items, workers=4, store=None):
    global _I
    P = near(items); H = {}
    for p in items:
        k = (p["module"], p["proto"])
        if k not in H: z = solids.proto(*k); H[k] = hashlib.sha1(z["v"].tobytes() + z["f"].tobytes() + (z["lv"].tobytes() if "lv" in z else b"")).hexdigest()[:16]
    M = [np.array(p["M"], float) for p in items]; Mi = [np.linalg.inv(m) for m in M]; keys = []
    for a, b in P: r = Mi[a] @ M[b]; keys.append(H[items[a]["module"], items[a]["proto"]] + H[items[b]["module"], items[b]["proto"]] + hashlib.sha1((np.round(r[:3, :3], 5) + 0.).tobytes() + (np.round(r[:3, 3], 2) + 0.).tobytes()).hexdigest()[:16])
    memo = {}
    if store and os.path.exists(store):
        try: memo = json.load(open(store))
        except Exception: memo = {}
    todo = {}; [todo.setdefault(k, ab) for k, ab in zip(keys, P) if k not in memo or memo[k][0] is None]; T = sorted(todo.items(), key=lambda q: (items[q[1][0]]["module"], items[q[1][0]]["proto"], items[q[1][1]]["proto"])); n = 12; C = [T[i:i + n] for i in range(0, len(T), n)]; _I = items
    if C:
        with mp.get_context("fork").Pool(workers, maxtasksperchild=40) as pool:
            for c, r in zip(C, pool.imap([_job, _job][0], [[ab for _, ab in c] for c in C])): memo.update({k: list(x) for (k, _), x in zip(c, r)})
    if store: json.dump({k: memo[k] for k in set(keys)}, open(store + ".new", "w")); os.replace(store + ".new", store)
    over, gap, err = [], {}, []
    for (i, j), k in zip(P, keys):
        a, b = items[i]["id"], items[j]["id"]; v, g = memo[k]
        if v is None: err.append((a, b, g)); continue
        gap[tuple(sorted((a, b)))] = g
        if v > check.OVER: over.append((a, b, round(v, 1)))
    return dict(pairs=len(P), really_computed=len(T), overlaps=sorted(over, key=lambda x: -x[2]), gap=gap, errors=err, touching={k for k, g in gap.items() if g <= check.TOUCH})
