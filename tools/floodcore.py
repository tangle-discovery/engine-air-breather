"""Compiled kernels of tools/flood.py (kept apart so that editing the engine set-up does not force a slow recompile)."""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
import numpy as np
from numba import njit, prange
JO = dict(cache=True, nogil=True)

@njit(**JO)
def _raster(V, F, y0, z0, h, ny, nz, j0, j1, cnt, ptr, out, fill):
    """Crossings of grid lines with one closed mesh. Edges are always evaluated from the lower vertex number, so two triangles never both miss or both catch a line."""
    for t in range(len(F)):
        a, b, c = F[t, 0], F[t, 1], F[t, 2]; ay, az, by, bz, cy, cz = V[a, 1], V[a, 2], V[b, 1], V[b, 2], V[c, 1], V[c, 2]
        D = (by - ay) * (cz - az) - (bz - az) * (cy - ay)
        if D == 0: continue
        g0 = max(j0, int(np.ceil((min(ay, by, cy) - y0) / h))); g1 = min(j1 - 1, int(np.floor((max(ay, by, cy) - y0) / h)))
        if g0 > g1: continue
        k0 = max(0, int(np.ceil((min(az, bz, cz) - z0) / h))); k1 = min(nz - 1, int(np.floor((max(az, bz, cz) - z0) / h)))
        if k0 > k1: continue
        sg = 1.0 if D > 0 else -1.0; leave = 1 if D > 0 else 0; xa, xb, xc = V[a, 0], V[b, 0], V[c, 0]; lo, hi = min(xa, xb, xc), max(xa, xb, xc)
        s1, p1y, p1z, q1y, q1z = (sg, ay, az, by, bz) if a < b else (-sg, by, bz, ay, az)
        s2, p2y, p2z, q2y, q2z = (sg, by, bz, cy, cz) if b < c else (-sg, cy, cz, by, bz)
        s3, p3y, p3z, q3y, q3z = (sg, cy, cz, ay, az) if c < a else (-sg, ay, az, cy, cz)
        for j in range(g0, g1 + 1):
            y = y0 + j * h
            for k in range(k0, k1 + 1):
                z = z0 + k * h
                e1 = (q1y - p1y) * (z - p1z) - (q1z - p1z) * (y - p1y)
                if not (s1 * e1 > 0 or (e1 == 0 and s1 > 0)): continue
                e2 = (q2y - p2y) * (z - p2z) - (q2z - p2z) * (y - p2y)
                if not (s2 * e2 > 0 or (e2 == 0 and s2 > 0)): continue
                e3 = (q3y - p3y) * (z - p3z) - (q3z - p3z) * (y - p3y)
                if not (s3 * e3 > 0 or (e3 == 0 and s3 > 0)): continue
                i = j * nz + k
                if fill:
                    w = abs(D); x = (abs(e2) * xa + abs(e3) * xb + abs(e1) * xc) / w; x = min(max(x, lo), hi); out[ptr[i] + cnt[i]] = 2 * int(np.round(x * 1000.0)) + leave
                cnt[i] += 1
@njit(parallel=True, cache=True)
def _union(ptr, X, n, L, close):
    """Sorted crossings -> metal intervals per line (union of all parts)."""
    m = np.zeros(n + 1, np.int64); lo = np.empty(len(X) // 2 + 1, np.int32); hi = np.empty(len(X) // 2 + 1, np.int32); st = np.empty(n, np.int64)
    for i in range(n): st[i] = ptr[i] // 2
    for i in prange(n):
        s = X[ptr[i]:ptr[i + 1]]; s.sort(); w = 0; q = st[i]; c = 0; a = 0
        for v in s:
            x = v >> 1
            if v & 1:
                w -= 1
                if w == 0:
                    x0, x1 = max(a, 0), min(x, L)
                    if x1 > x0:
                        if c and x0 - hi[q + c - 1] <= close: hi[q + c - 1] = max(hi[q + c - 1], x1)
                        else: lo[q + c] = x0; hi[q + c] = x1; c += 1
            else:
                if w == 0: a = x
                w += 1
        m[i + 1] = c
    p = np.cumsum(m); lo2 = np.empty(p[-1], np.int32); hi2 = np.empty(p[-1], np.int32)
    for i in prange(n):
        for c in range(m[i + 1]): lo2[p[i] + c] = lo[st[i] + c]; hi2[p[i] + c] = hi[st[i] + c]
    return p, lo2, hi2
@njit(**JO)
def _merge4(ptr, lo, hi, js, gap, a, b):
    """Union of up to 4 lines; gaps up to `gap` are closed. a, b = output or empty arrays (count only)."""
    n = len(js); p = np.empty(4, np.int64); e = np.empty(4, np.int64); c = 0; top = 0; w = len(a) > 0
    for i in range(n): p[i] = ptr[js[i]]; e[i] = ptr[js[i] + 1]
    while True:
        k = -1
        for i in range(n):
            if p[i] < e[i] and (k < 0 or lo[p[i]] < lo[p[k]]): k = i
        if k < 0: return c
        x0, x1 = lo[p[k]], hi[p[k]]; p[k] += 1
        if c and x0 - top <= gap:
            if x1 > top:
                top = x1
                if w: b[c - 1] = x1
        else:
            if w: a[c] = x0; b[c] = x1
            top = x1; c += 1
@njit(parallel=True, cache=True)
def _dilate(ptr, lo, hi, ny, nz, gap, o=1):
    n = ny * nz; m = np.zeros(n + 1, np.int64); none = np.empty(0, np.int32)
    for j in prange(ny):
        js = np.empty(4, np.int64)
        for k in range(nz):
            j2, k2 = min(j + o, ny - 1), min(k + o, nz - 1); js[0] = j * nz + k; js[1] = j2 * nz + k; js[2] = j * nz + k2; js[3] = j2 * nz + k2; m[j * nz + k + 1] = _merge4(ptr, lo, hi, js, gap, none, none)
    p = np.cumsum(m); a = np.empty(p[-1], np.int32); b = np.empty(p[-1], np.int32)
    for j in prange(ny):
        js = np.empty(4, np.int64)
        for k in range(nz):
            i = j * nz + k
            if p[i + 1] > p[i]:
                j2, k2 = min(j + o, ny - 1), min(k + o, nz - 1); js[0] = i; js[1] = j2 * nz + k; js[2] = j * nz + k2; js[3] = j2 * nz + k2; _merge4(ptr, lo, hi, js, gap, a[p[i]:p[i + 1]], b[p[i]:p[i + 1]])
    return p, a, b
@njit(parallel=True, cache=True)
def _empty(ptr, lo, hi, n, L, gap):
    """Complement of the metal per line."""
    m = np.zeros(n + 1, np.int64)
    for i in prange(n):
        c = 0; x = 0
        for q in range(ptr[i], ptr[i + 1]):
            if lo[q] - x > gap: c += 1
            x = hi[q]
        if L - x > gap: c += 1
        m[i + 1] = c
    p = np.cumsum(m); a = np.empty(p[-1], np.int32); b = np.empty(p[-1], np.int32)
    for i in prange(n):
        c = p[i]; x = 0
        for q in range(ptr[i], ptr[i + 1]):
            if lo[q] - x > gap: a[c] = x; b[c] = lo[q]; c += 1
            x = hi[q]
        if L - x > gap: a[c] = x; b[c] = L
    return p, a, b
@njit(**JO)
def _find(P, i):
    while P[i] != i: P[i] = P[P[i]]; i = P[i]
    return i
@njit(**JO)
def _label(p, a, b, ny, nz, gap):
    P = np.arange(len(a)).astype(np.int32)
    for j in range(ny):
        for k in range(nz):
            i = j * nz + k
            for d in range(2):
                if (d == 0 and j + 1 >= ny) or (d == 1 and k + 1 >= nz): continue
                i2 = i + (nz if d == 0 else 1); u, v, ue, ve = p[i], p[i2], p[i + 1], p[i2 + 1]
                while u < ue and v < ve:
                    if min(b[u], b[v]) - max(a[u], a[v]) > gap:
                        x, y = _find(P, u), _find(P, v)
                        if x < y: P[y] = x
                        elif y < x: P[x] = y
                    if b[u] < b[v]: u += 1
                    else: v += 1
    for i in range(len(P)): P[i] = _find(P, i)
    return P
@njit(**JO)
def _bfs(p, a, b, ny, nz, gap, col, s, target, lab, tl):
    """Shortest chain of stretches from s to node `target`."""
    pre = np.full(len(a), -1, np.int32); q = np.empty(len(a) if len(a) < 200_000_000 else 200_000_000, np.int32); q[0] = s; pre[s] = s; h, t = 0, 1
    while h < t:
        u = q[h]; h += 1
        if u == target: break
        i = col[u]; j, k = i // nz, i % nz
        for d in range(4):
            if d == 0:
                if j + 1 >= ny: continue
                i2 = i + nz
            elif d == 1:
                if j == 0: continue
                i2 = i - nz
            elif d == 2:
                if k + 1 >= nz: continue
                i2 = i + 1
            else:
                if k == 0: continue
                i2 = i - 1
            for v in range(p[i2], p[i2 + 1]):
                if pre[v] < 0 and min(b[u], b[v]) - max(a[u], a[v]) > gap: pre[v] = u; q[t] = v; t += 1
    return pre
@njit(**JO)
def _cols(p, n):
    c = np.empty(p[-1], np.int32)
    for i in range(n): c[p[i]:p[i + 1]] = i
    return c

@njit(parallel=True, cache=True)
def _join(p, lo, hi, q, x0, x1, n):
    m = np.zeros(n + 1, np.int64)
    for i in range(n): m[i + 1] = p[i + 1] - p[i] + q[i + 1] - q[i]
    r = np.cumsum(m); a = np.empty(r[-1], np.int32); b = np.empty(r[-1], np.int32); e = np.zeros(n, np.int64)
    for i in prange(n):
        c = r[i]
        for k in range(p[i], p[i + 1]): a[c] = lo[k]; b[c] = hi[k]; c += 1
        for k in range(q[i], q[i + 1]):          # insert in order, then merge
            v0, v1 = x0[k], x1[k]; j = c - 1
            while j >= r[i] and a[j] > v0: a[j + 1] = a[j]; b[j + 1] = b[j]; j -= 1
            a[j + 1] = v0; b[j + 1] = v1; c += 1
            w = r[i]
            for j in range(r[i] + 1, c):
                if a[j] <= b[w]: b[w] = max(b[w], b[j])
                else: w += 1; a[w] = a[j]; b[w] = b[j]
            c = w + 1
        e[i] = c - r[i]
    m[1:] = e; s = np.cumsum(m); a2 = np.empty(s[-1], np.int32); b2 = np.empty(s[-1], np.int32)
    for i in prange(n):
        for k in range(e[i]): a2[s[i] + k] = a[r[i] + k]; b2[s[i] + k] = b[r[i] + k]
    return s, a2, b2

@njit(cache=True)
def _bvh(C, B0, B1, leaf=6):
    n = len(C); o = np.arange(n); cap = max(4, 4 * n // leaf + 16); L = np.zeros((cap, 3)); H = np.zeros((cap, 3)); K = np.zeros((cap, 3), np.int64); st = [(0, 0, n)]; m = 1
    while st:
        q, a, b = st.pop()
        for d in range(3): L[q, d] = B0[o[a:b], d].min(); H[q, d] = B1[o[a:b], d].max()
        if b - a <= leaf: K[q] = np.array([-1, a, b]); continue
        w = np.array([C[o[a:b], d].max() - C[o[a:b], d].min() for d in range(3)]); d = int(np.argmax(w)); o[a:b] = o[a:b][np.argsort(C[o[a:b], d])]; c = (a + b) // 2; K[q] = np.array([m, m + 1, 0]); st.append((m, a, c)); st.append((m + 1, c, b)); m += 2
    return o, L, H, K
@njit(parallel=True, cache=True)
def _shoot(P, D, V, F, o, L, H, K, far):
    T = np.full(len(P), far); I = np.full(len(P), -1, np.int64)
    for r in prange(len(P)):
        p, d = P[r], D[r]; inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d); st = np.zeros(96, np.int64); s = 1
        while s:
            s -= 1; q = st[s]; t0, t1 = 1e-4, T[r]
            for k in range(3): a, b = (L[q, k] - p[k]) * inv[k], (H[q, k] - p[k]) * inv[k]; t0 = max(t0, min(a, b)); t1 = min(t1, max(a, b))
            if t0 > t1 + 1e-9: continue
            if K[q, 0] >= 0: st[s] = K[q, 0]; st[s + 1] = K[q, 1]; s += 2; continue
            for i in range(K[q, 1], K[q, 2]):
                f = o[i]; a = V[F[f, 0]]; u = V[F[f, 1]] - a; v = V[F[f, 2]] - a; h = np.cross(d, v); g = u @ h
                if abs(g) < 1e-14: continue
                w = p - a; x = (w @ h) / g
                if x < 0 or x > 1: continue
                c = np.cross(w, u); y = (d @ c) / g
                if y < 0 or x + y > 1: continue
                t = (v @ c) / g
                if 1e-4 < t < T[r]: T[r] = t; I[r] = f
    return T, I
def walls(items, n=3000, far=60.0, agree=3):
    """items [(id, V, F)]. Rays go inward from random surface points; a wall counts only where the far side faces away within 40 deg (so sharp edges and chamfers do not count). The figure is the
    `agree`-th smallest of the samples, so one odd sample cannot set it."""
    o = []; rng = np.random.default_rng(1)
    for i, V, F in items:
        V = np.asarray(V, float); F = np.asarray(F).astype(np.int64); A = V[F]; N = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); a = np.linalg.norm(N, axis=1); k = a > 1e-9; F, A, N, a = F[k], A[k], N[k] / a[k, None], a[k]
        f = rng.choice(len(F), n, p=a / a.sum()); u = np.sqrt(rng.random(n)); v = rng.random(n); P = A[f, 0] * (1 - u)[:, None] + A[f, 1] * (u * (1 - v))[:, None] + A[f, 2] * (u * v)[:, None]
        b = _bvh(A.mean(1), A.min(1), A.max(1)); t, j = _shoot(P, -N[f], V, F, *b, far); ok = (j >= 0) & (t > .02); ok[ok] = -(N[f][ok] * N[j[ok]]).sum(1) > .766
        if ok.sum() < agree: continue
        q = np.where(ok)[0][np.argsort(t[ok])]; w = q[agree - 1]; o.append(dict(id=i, thinnest_mm=round(float(t[w]), 2), median_mm=round(float(np.median(t[ok])), 2), at=P[w].round(1).tolist(), share_below_1p5=round(float((t[ok] < 1.45).mean()), 3)))
    return sorted(o, key=lambda q: q["thinnest_mm"])
def clearance(rot, static, limit=0.2, reach=2.0):
    """Smallest gap between every rotating part and every static part near it."""
    import solids; bad, small = [], None
    for a in rot:
        for b in static:
            A, B = np.array(a["bbox"]), np.array(b["bbox"])
            if (A[:3] > B[3:] + reach).any() or (B[:3] > A[3:] + reach).any(): continue
            g = float(solids.solid(a).min_gap(solids.solid(b), reach))
            if g < reach and (small is None or g < small[0]): small = (g, a["id"], b["id"])
            if g < limit: bad.append((a["id"], b["id"], round(g, 3)))
    return dict(too_close=sorted(bad, key=lambda q: q[2]), smallest_mm=None if small is None else round(small[0], 3), smallest_between=None if small is None else small[1:])
