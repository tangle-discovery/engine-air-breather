"""Straight-line sweep test between two closed solids, for ALL distances at once (used by tools/assembly.py).
Both solids are cut into parallel columns (h x h, h = 0.2 mm on small parts, never above FINE for an accepted path) running along the direction of travel. In each column the solids are exact
intervals along the travel, so nothing can be jumped over between two positions: the overlap volume V(s) is known for every distance s.
Blocked = distances where V(s) > 2 mm3 (the limit of tools/check.py), or where a core at least CORE mm wide of one part goes through the other even if the volume is small (thin foil, wire)."""
import os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault("NUMBA_CACHE_DIR", R + "/run/scratch/assembly/numba")
import numpy as np
from numba import njit
TOL, DS, H0, FINE, CORE, SKIN = 2.0, 0.1, 0.2, 0.35, 0.8, 0.06

@njit(nogil=True, cache=True)
def _raster(P, F, u0, v0, h, nu, nv, start, Z, fill):
    """fill=0: count crossings per column into start[1:]; fill=1: write heights to Z using start as write pointers."""
    u1 = u0 + nu * h; v1 = v0 + nv * h; us = np.empty(3); zs = np.empty(3)
    for t in range(F.shape[0]):
        a, b, c = F[t, 0], F[t, 1], F[t, 2]
        va, vb, vc = P[a, 1], P[b, 1], P[c, 1]; lo = min(va, vb, vc); hi = max(va, vb, vc)
        if hi < v0 or lo > v1: continue
        ua, ub, uc = P[a, 0], P[b, 0], P[c, 0]
        if max(ua, ub, uc) < u0 or min(ua, ub, uc) > u1: continue
        j0 = max(0, int(np.ceil((lo - v0) / h - .5))); j1 = min(nv - 1, int(np.floor((hi - v0) / h - .5)) + 1)
        for j in range(j0, j1 + 1):
            y = v0 + (j + .5) * h; k = 0
            for e in range(3):
                p, q = F[t, e], F[t, (e + 1) % 3]
                if P[p, 1] > P[q, 1] or (P[p, 1] == P[q, 1] and p > q): p, q = q, p
                if P[p, 1] <= y and y < P[q, 1]:
                    w = (y - P[p, 1]) / (P[q, 1] - P[p, 1]); us[k] = P[p, 0] + w * (P[q, 0] - P[p, 0]); zs[k] = P[p, 2] + w * (P[q, 2] - P[p, 2]); k += 1
            if k != 2: continue
            if us[0] > us[1]: us[0], us[1] = us[1], us[0]; zs[0], zs[1] = zs[1], zs[0]
            i0 = max(0, int(np.ceil((us[0] - u0) / h - .5))); i1 = min(nu - 1, int(np.ceil((us[1] - u0) / h - .5)) - 1); L = us[1] - us[0]
            for i in range(i0, i1 + 1):
                m = j * nu + i
                if fill:
                    w = (u0 + (i + .5) * h - us[0]) / L; Z[start[m]] = zs[0] + w * (zs[1] - zs[0]); start[m] += 1
                else: start[m + 1] += 1
@njit(nogil=True, cache=True)
def _columns(P, F, u0, v0, h, nu, nv):
    n = nu * nv; st = np.zeros(n + 1, np.int64); _raster(P, F, u0, v0, h, nu, nv, st, np.empty(0, np.float32), 0)
    for i in range(n): st[i + 1] += st[i]
    Z = np.empty(st[n], np.float32); w = st[:n].copy(); _raster(P, F, u0, v0, h, nu, nv, w, Z, 1); odd = 0
    for i in range(n):
        a, b = st[i], st[i + 1]
        if (b - a) & 1: odd += 1
        for x in range(a + 1, b):
            z = Z[x]; y = x - 1
            while y >= a and Z[y] > z: Z[y + 1] = Z[y]; y -= 1
            Z[y + 1] = z
    return st, Z, odd
@njit(nogil=True, cache=True)
def _add(D, x, w):
    i = int(x); f = x - i; D[i] += w * (1 - f); D[i + 1] += w * f
@njit(nogil=True, cache=True)
def _volume(sa, Za, sb, Zb, D, s0):
    hit = 0
    for m in range(sa.shape[0] - 1):
        if sa[m] == sa[m + 1] or sb[m] == sb[m + 1]: continue
        hit += 1
        for i in range(sa[m], sa[m + 1] - 1, 2):
            a0, a1 = Za[i], Za[i + 1]
            for j in range(sb[m], sb[m + 1] - 1, 2):
                b0, b1 = Zb[j], Zb[j + 1]
                _add(D, (b0 - a1 - s0) / DS, 1.); _add(D, (b0 - a0 - s0) / DS, -1.); _add(D, (b1 - a1 - s0) / DS, -1.); _add(D, (b1 - a0 - s0) / DS, 1.)
    return hit
@njit(nogil=True, cache=True)
def _core(sa, Za, sb, Zb, nu, nv, k, C, s0):
    """Marks distances where five columns (centre and four k away: left, right, up, down) are all inside at once."""
    n = nu * nv; cnt = np.zeros(n + 1, np.int64)
    for m in range(n): cnt[m + 1] = cnt[m] + ((sa[m + 1] - sa[m]) // 2) * ((sb[m + 1] - sb[m]) // 2)
    I = np.empty((cnt[n], 2), np.float32); num = np.zeros(n, np.int64); cur = np.empty((64, 2), np.float32); nxt = np.empty((64, 2), np.float32)
    for m in range(n):
        if cnt[m] == cnt[m + 1]: continue
        w = cnt[m]
        for i in range(sa[m], sa[m + 1] - 1, 2):
            for j in range(sb[m], sb[m + 1] - 1, 2):
                lo = Zb[j] - Za[i + 1] + SKIN; hi = Zb[j + 1] - Za[i] - SKIN
                if hi > lo:
                    x = w - 1
                    while x >= cnt[m] and I[x, 0] > lo: I[x + 1, 0] = I[x, 0]; I[x + 1, 1] = I[x, 1]; x -= 1
                    I[x + 1, 0] = lo; I[x + 1, 1] = hi; w += 1
        o = cnt[m]
        for x in range(cnt[m] + 1, w):
            if I[x, 0] <= I[o, 1]: I[o, 1] = max(I[o, 1], I[x, 1])
            else: o += 1; I[o, 0] = I[x, 0]; I[o, 1] = I[x, 1]
        num[m] = o - cnt[m] + 1 if w > cnt[m] else 0
    for jv in range(k, nv - k):
        for iu in range(k, nu - k):
            m = jv * nu + iu
            if num[m] == 0: continue
            q = (m - k, m + k, m - k * nu, m + k * nu)
            if num[q[0]] == 0 or num[q[1]] == 0 or num[q[2]] == 0 or num[q[3]] == 0: continue
            na = num[m]
            if na > cur.shape[0]: cur = np.empty((na * 2, 2), np.float32)
            for x in range(na): cur[x, 0] = I[cnt[m] + x, 0]; cur[x, 1] = I[cnt[m] + x, 1]
            for l in range(4):
                p = q[l]; np_ = num[p]; w = 0
                if na + np_ > nxt.shape[0]: nxt = np.empty(((na + np_) * 2, 2), np.float32)
                x = 0; y = 0
                while x < na and y < np_:
                    lo = max(cur[x, 0], I[cnt[p] + y, 0]); hi = min(cur[x, 1], I[cnt[p] + y, 1])
                    if hi - lo > .02: nxt[w, 0] = lo; nxt[w, 1] = hi; w += 1
                    if cur[x, 1] < I[cnt[p] + y, 1]: x += 1
                    else: y += 1
                cur, nxt = nxt, cur; na = w
                if na == 0: break
            for x in range(na):
                i0 = int(np.ceil((cur[x, 0] - s0) / DS)); i1 = int((cur[x, 1] - s0) / DS) + 1
                if i1 > i0: C[i0] += 1; C[i1] -= 1
@njit(nogil=True, cache=True)
def _turn(V, B):
    P = np.empty_like(V)
    for i in range(V.shape[0]):
        for k in range(3): P[i, k] = V[i, 0] * B[k, 0] + V[i, 1] * B[k, 1] + V[i, 2] * B[k, 2]
    return P
@njit(nogil=True, cache=True)
def _trim(P, F, a, b, c, d):
    K_ = np.empty(F.shape[0], np.int64); n = 0
    for t in range(F.shape[0]):
        i, j, k = F[t, 0], F[t, 1], F[t, 2]
        if max(P[i, 0], P[j, 0], P[k, 0]) >= a and min(P[i, 0], P[j, 0], P[k, 0]) <= c and max(P[i, 1], P[j, 1], P[k, 1]) >= b and min(P[i, 1], P[j, 1], P[k, 1]) <= d: K_[n] = t; n += 1
    return F[K_[:n]]

def basis(d, turn=0.0):
    d = np.asarray(d, float) / np.linalg.norm(d); a = np.eye(3)[np.argmin(np.abs(d))]; u = np.cross(d, a); u /= np.linalg.norm(u); v = np.cross(d, u); c, q = np.cos(turn), np.sin(turn); return np.stack([c * u + q * v, c * v - q * u, d])
def profile(VA, FA, VB, FB, d, coarse=0, tile=640, stats=None, turn=0.0):
    """Blocked distances for A moved by s*d (s from -infinity to +infinity), B fixed. Returns (intervals [[s0,s1],..], volume at s=0, column width used). coarse: largest number of columns (0 = fine)."""
    B = basis(d, turn); A_, B_ = _turn(np.asarray(VA, np.float64), B), _turn(np.asarray(VB, np.float64), B); la, ha, lb, hb = A_.min(0), A_.max(0), B_.min(0), B_.max(0); lo, hi = np.maximum(la, lb)[:2], np.minimum(ha, hb)[:2]; w = hi - lo; none = (np.zeros((0, 2), np.float32), 0.0, 0.0)
    if (w <= 1e-3).any(): return none
    ar = w[0] * w[1]; h = min(max(H0, (ar / 1.5e6) ** .5), FINE)
    if coarse: h = max(h, (ar / coarse) ** .5)
    q = max(.02, w.min() / 3)                                  # very narrow shared strip: finer columns
    if q < h and ar / q ** 2 < 4e6: h = q
    s0 = lb[2] - ha[2] - 2 * DS; n = int((hb[2] - la[2] - s0) / DS) + 5; D = np.zeros(n); k = max(1, int(round(CORE / 2 / h))); lo = lo - .371 * h; nu, nv = (np.ceil((hi - lo) / h)).astype(int) + 1; small = h < CORE / 1.9; T = []
    fa, fb = np.asarray(FA, np.int64), np.asarray(FB, np.int64)
    e = hi + 2 * h; fa, fb = _trim(A_, fa, lo[0], lo[1], e[0], e[1]), _trim(B_, fb, lo[0], lo[1], e[0], e[1])          # only triangles over the shared window
    if not len(fa) or not len(fb): return none[0], 0.0, h
    for a in range(0, nu, tile):
        for b in range(0, nv, tile):
            mu, mv = min(tile + 2 * k, nu - a), min(tile + 2 * k, nv - b); o = (lo[0] + a * h, lo[1] + b * h)
            iu, iv = min(tile, nu - a), min(tile, nv - b)
            sa, Za, oa = _columns(A_, fa, o[0], o[1], h, iu, iv)
            if not len(Za): continue
            sb, Zb, ob = _columns(B_, fb, o[0], o[1], h, iu, iv)
            if stats is not None: stats["odd"] = stats.get("odd", 0) + oa + ob; stats["cols"] = stats.get("cols", 0) + iu * iv
            if len(Zb) and _volume(sa, Za, sb, Zb, D, s0): T.append((o, mu, mv))
    if not T: return none[0], 0.0, h
    V = np.r_[0., np.cumsum(np.cumsum(D))[:-1]] * DS * h * h; v0 = float(V[int(round(-s0 / DS))]) if 0 <= -s0 / DS < n else 0.0; bad = V > max(TOL, 1.05 * v0 + .02)
    if small and (V[~bad] > .02).any() and not coarse:
        C = np.zeros(n + 2, np.int64)
        for o, mu, mv in T:
            sa, Za, _ = _columns(A_, fa, o[0], o[1], h, mu, mv); sb, Zb, _ = _columns(B_, fb, o[0], o[1], h, mu, mv); _core(sa, Za, sb, Zb, mu, mv, k, C, s0)
        bad |= np.cumsum(C)[:n] > 0
    e = np.flatnonzero(np.diff(np.r_[0, bad.astype(np.int8), 0])); return (e.reshape(-1, 2) * DS + s0 + [-DS, 0]).astype(np.float32), v0, h
GRACE = .5
def first_block(iv, sign, L=np.inf):
    """First blocked distance going sign*d, or None if free over 0..L. Contact that dies out within GRACE mm of the start (seated faces) is not a block."""
    if not len(iv): return None
    q = iv if sign > 0 else -iv[:, ::-1]; q = q[(q[:, 1] > GRACE) & (q[:, 0] < L)]
    return None if not len(q) else float(max(q[:, 0].min(), 0.0))
def warm():
    """Compile everything once, in one thread, before threads use it."""
    v = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, .3]], float); f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]); profile(v, f, v + [0, 0, 9.], f, (0, 0, 1)); profile(v * 3, f, v * 3 + [0, 0, 9.], f, (0, 0, 1))
