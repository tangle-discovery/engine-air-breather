"""Writes the engine as one GLB (used by build.py):  write(path, parts, limit_MB=25, tol=0)  and  check(path, parts).
One named node per part (node name = part id, extras name/group), identical parts share one mesh, Y up, metres. Node translation = the part's place: to explode, add (ex, ez, -ey)/1000 of parts.json 'explode'.
Small because: int16 positions (KHR_mesh_quantization, step = part size / 65534, undone by the node's scale), int8 normals split at 33 degrees, 16-bit indices where they fit, 8-bit COLOR_0 only where a part has heat tint.
  python3 tools/glb.py [out.glb]   writes and checks a GLB of whatever is in out/_cache"""
import json, os, struct, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np, solids
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from common import MATERIALS
CREASE = 33.0
# oxide colours on nickel alloys after heating in air (illustrative): kelvin, sRGB. The renderer (tools/looks.py) uses this same table.
TINT = [(300, None), (520, None), (600, (.86, .72, .45)), (680, (.72, .48, .32)), (740, (.52, .32, .50)), (800, (.32, .37, .63)), (880, (.42, .53, .62)), (980, (.55, .51, .46)), (1200, (.42, .37, .33))]
TINT_MIX = .85
ROUGH = {"machined": -.10, "polished": -.16, "cast": .16, "printed": .18, "blasted": .18, "brushed": 0, "coated": .1, "lathe": -.06, "": 0}
def lin(c): c = np.asarray(c, float); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
_T = np.array([t for t, _ in TINT], float); _C = np.array([lin(c or (1, 1, 1)) for _, c in TINT])
def tint(T): return 1 - TINT_MIX + TINT_MIX * np.stack([np.interp(T, _T, _C[:, k]) for k in range(3)], 1)          # linear multiplier on the base colour

def smooth(v, f, crease=CREASE):
    """Splits vertices along edges sharper than crease. Returns (index of the original vertex, unit normal) per new vertex, and new faces."""
    p = v[f]; fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); ar = np.linalg.norm(fn, axis=1); u = fn / np.maximum(ar, 1e-12)[:, None]; n = len(f)
    e = np.concatenate([np.stack([f[:, k], f[:, (k + 1) % 3]], 1) for k in range(3)]).astype(np.int64); a = np.tile(np.arange(n), 3); c0 = np.concatenate([np.arange(n) * 3 + k for k in range(3)]); c1 = np.concatenate([np.arange(n) * 3 + (k + 1) % 3 for k in range(3)])
    fw = e[:, 0] < e[:, 1]; N = int(f.max()) + 1; key = np.where(fw, e[:, 0] * N + e[:, 1], e[:, 1] * N + e[:, 0]); s1, s2 = np.flatnonzero(fw), np.flatnonzero(~fw); s1 = s1[np.argsort(key[s1], kind="stable")]; s2 = s2[np.argsort(key[s2], kind="stable")]
    if len(s1) != len(s2) or not (key[s1] == key[s2]).all():          # not every edge has exactly two faces: pair what can be paired
        _, i1, i2 = np.intersect1d(key[s1], key[s2], return_indices=True); s1, s2 = s1[i1], s2[i2]
    ok = (u[a[s1]] * u[a[s2]]).sum(1) > np.cos(np.radians(crease)); s1, s2 = s1[ok], s2[ok]
    i = np.r_[c0[s1], c1[s1]]; j = np.r_[c1[s2], c0[s2]]; k, lab = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), (3 * n, 3 * n)), directed=False)
    ang = np.empty((n, 3))
    for q in range(3):
        d1, d2 = p[:, (q + 1) % 3] - p[:, q], p[:, (q + 2) % 3] - p[:, q]; ang[:, q] = np.arccos(np.clip((d1 * d2).sum(1) / np.maximum(np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1), 1e-12), -1, 1))
    w = u[:, None] * (ang * (ar > 1e-10)[:, None])[:, :, None]; nn = np.stack([np.bincount(lab, w[:, :, q].ravel(), k) for q in range(3)], 1); L = np.linalg.norm(nn, axis=1); bad = L < 1e-9; nn[bad] = (1, 0, 0); nn /= np.where(bad, 1, L)[:, None]
    src = np.empty(k, np.int64); src[lab] = f.ravel(); return src, nn, lab.reshape(-1, 3)

def shape(mod, f, tol=0.0):
    """(v, f, heat or None) of a proto: its light twin if it has one, simplified by at most tol mm."""
    z = solids.proto(mod, f); v, t, h = (z["lv"], z["lf"], z.get("lheat")) if "lv" in z else (z["v"], z["f"], z.get("heat"))
    if tol > 0 and len(t) > 300:
        from manifold3d import Manifold, Mesh
        size = float((v.max(0) - v.min(0)).max()); q = Manifold(Mesh(v.astype(np.float32), t.astype(np.uint32))).simplify(min(tol, size / 150)).to_mesh(); v2, t2 = np.asarray(q.vert_properties)[:, :3].astype(float), np.asarray(q.tri_verts)
        if 0 < len(t2) < len(t):
            if h is not None: from scipy.spatial import cKDTree; h = h[cKDTree(v).query(v2)[1]]
            v, t = v2, t2
    return v, t.astype(np.int64), h

def _write(path, parts, tol):
    from scipy.spatial.transform import Rotation
    buf, views, acc, mesh, nodes, mats, mi, me = bytearray(), [], [], [], [], [], {}, {}; tris = drawn = 0
    def view(b, target, stride=None):
        while len(buf) % 4: buf.append(0)
        views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(b), target=target) | (dict(byteStride=stride) if stride else {})); buf.extend(b); return len(views) - 1
    def access(**k): acc.append(k); return len(acc) - 1
    Y = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)                                       # engine (x, y, z up) -> glTF (x, z, -y), Y up
    for p in parts:
        mk = (p["material"], p.get("finish", "")); k = (p["module"], p["proto"]) + mk
        if mk not in mi:
            _, c, met, ro, *_ = MATERIALS[mk[0]]; mi[mk] = len(mats); mats.append(dict(name=" / ".join(x for x in mk if x), pbrMetallicRoughness=dict(baseColorFactor=[round(float(x), 4) for x in lin(c)] + [1.0], metallicFactor=met, roughnessFactor=round(min(1, max(.04, ro + ROUGH.get(mk[1], 0))), 3))))
        if k not in me:
            v, f, h = shape(p["module"], p["proto"], tol); lo, hi = v.min(0), v.max(0); ctr = (lo + hi) / 2; s = float((hi - lo).max()) / 2 / 32767 or 1e-6
            src, nn, idx = smooth(v, f); q = np.zeros(len(src), np.dtype([("p", "<i2", 4), ("n", "i1", 4)] + ([("c", "u1", 4)] if h is not None else []))); q["p"][:, :3] = np.round((v[src] - ctr) / s); q["n"][:, :3] = np.round(nn * 127)
            bad = (idx[:, 0] == idx[:, 1]) | (idx[:, 1] == idx[:, 2]) | (idx[:, 0] == idx[:, 2]); idx = idx[~bad]; st = q.dtype.itemsize; at = dict()
            if h is not None: q["c"][:, :3] = np.round(tint(h[src]) * 255); q["c"][:, 3] = 255
            b = view(q.tobytes(), 34962, st); n = len(q); at["POSITION"] = access(bufferView=b, byteOffset=0, componentType=5122, count=n, type="VEC3", min=q["p"][:, :3].min(0).tolist(), max=q["p"][:, :3].max(0).tolist()); at["NORMAL"] = access(bufferView=b, byteOffset=8, componentType=5120, normalized=True, count=n, type="VEC3")
            if h is not None: at["COLOR_0"] = access(bufferView=b, byteOffset=12, componentType=5121, normalized=True, count=n, type="VEC4")
            small = n < 65535; i = access(bufferView=view(idx.astype("<u2" if small else "<u4").tobytes(), 34963), componentType=5123 if small else 5125, count=idx.size, type="SCALAR")
            me[k] = (len(mesh), ctr, s, len(idx)); mesh.append(dict(name=f"{k[0]}_{k[1]}", primitives=[dict(attributes=at, indices=i, material=mi[mk])])); tris += len(idx)
        m, ctr, s, nt = me[k]; drawn += nt; M = np.asarray(p["M"], float); t = Y @ (M[:3, :3] @ ctr + M[:3, 3]) / 1000; r = Rotation.from_matrix(Y @ M[:3, :3]).as_quat()
        nodes.append(dict(name=p["id"], mesh=m, translation=[round(float(x), 7) for x in t], rotation=[round(float(x), 7) for x in r], scale=[s / 1000] * 3, extras=dict(name=p["name"], group=p["group"])))
    while len(buf) % 4: buf.append(0)
    g = dict(asset=dict(version="2.0", generator="tools/glb.py"), extensionsUsed=["KHR_mesh_quantization"], extensionsRequired=["KHR_mesh_quantization"], scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=mesh, materials=mats, accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(buf))])
    j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4); os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".new", "wb") as fh: fh.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(buf), 0x004E4942) + bytes(buf))
    os.replace(path + ".new", path); return dict(MB=round(os.path.getsize(path) / 1e6, 2), unique_triangles=tris, drawn_triangles=drawn, meshes=len(mesh), materials=len(mats), simplified_mm=tol)

def write(path, parts, limit_MB=25.0, tol=0.0):
    """If the file is over the limit, shapes are simplified a little more each time until it fits; the result says by how much."""
    for t in [tol] + [x for x in (.03, .06, .1, .2, .4, .8) if x > tol]:
        r = _write(path, parts, t)
        if r["MB"] < limit_MB: break
    return r

def read(path):
    b = open(path, "rb").read(); magic, ver, n = struct.unpack("<III", b[:12]); jl, jt = struct.unpack("<II", b[12:20]); g = json.loads(b[20:20 + jl]); bl, bt = struct.unpack("<II", b[20 + jl:28 + jl]); return (magic, ver, n, len(b), jt, bt, bl), g, b[28 + jl:28 + jl + bl]

def check(path, parts, limit_MB=25.0):
    """Structure and geometry, read back from the file. Returns dict(passed, problems)."""
    bad = []; (magic, ver, n, size, jt, bt, bl), g, B = read(path); V, A = g["bufferViews"], g["accessors"]; W = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4}; K = dict(SCALAR=1, VEC3=3, VEC4=4); D = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4"}
    if magic != 0x46546C67 or ver != 2 or n != size or jt != 0x4E4F534A or bt != 0x004E4942 or bl != g["buffers"][0]["byteLength"]: bad.append("bad header or chunk lengths")
    if size >= limit_MB * 1e6: bad.append(f"{size / 1e6:.1f} MB is over {limit_MB} MB")
    names = [q["name"] for q in g["nodes"]]; ids = [p["id"] for p in parts]
    if len(set(names)) != len(names): bad.append("node names repeat")
    if set(names) != set(ids): bad.append(f"names differ from parts: missing {sorted(set(ids) - set(names))[:5]}, extra {sorted(set(names) - set(ids))[:5]}")
    for i, a in enumerate(A):
        v = V[a["bufferView"]]; w = W[a["componentType"]] * K[a["type"]]; st = v.get("byteStride", w); o = a.get("byteOffset", 0)
        if o + st * (a["count"] - 1) + w > v["byteLength"] or v["byteOffset"] + v["byteLength"] > len(B): bad.append(f"accessor {i} runs past its data")
        if (v["byteOffset"] + o) % W[a["componentType"]] or st % 4 and "byteStride" in v: bad.append(f"accessor {i} is misaligned")
    def arr(i): a = A[i]; v = V[a["bufferView"]]; k = K[a["type"]]; d = np.dtype(D[a["componentType"]]); return np.ndarray((a["count"], k), d, B, v["byteOffset"] + a.get("byteOffset", 0), (v.get("byteStride", d.itemsize * k), d.itemsize))
    P = {}
    for i, m in enumerate(g["meshes"]):
        q = m["primitives"][0]; p = arr(q["attributes"]["POSITION"]).astype(float); f = arr(q["indices"]); nn = arr(q["attributes"]["NORMAL"]) / 127
        if f.max() >= len(p): bad.append(f"mesh {m['name']}: index out of range")
        if abs(np.linalg.norm(nn, axis=1) - 1).max() > .03: bad.append(f"mesh {m['name']}: normals not unit length")
        P[i] = p
    from scipy.spatial.transform import Rotation
    by = {p["id"]: p for p in parts}; worst = 0.0
    for q in g["nodes"]:
        if q["name"] not in by: continue
        x = (P[q["mesh"]] * q["scale"][0]) @ Rotation.from_quat(q["rotation"]).as_matrix().T + q["translation"]; x = np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1) * 1000; M = np.asarray(by[q["name"]]["M"]); s = by[q["name"]]; z = solids.proto(s["module"], s["proto"]); v = z["v"] @ M[:3, :3].T + M[:3, 3]
        d = float(max(abs(x.min(0) - v.min(0)).max(), abs(x.max(0) - v.max(0)).max()))
        if d > 1.0: bad.append(f"{q['name']}: {d:.1f} mm away from its solid")
        worst = max(worst, d)
    try:
        import trimesh; t = set(trimesh.load(path, process=False).graph.nodes_geometry)
        if t != set(ids): bad.append(f"trimesh reads {len(t)} parts, expected {len(ids)}")
    except Exception as e: bad.append("trimesh cannot load it: " + str(e)[:200])
    return dict(passed=not bad, nodes=len(names), worst_position_error_mm=round(worst, 3), problems=bad[:20])

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else f"{R}/out/engine.glb"; P = solids.metas(); print(write(out, P)); print(check(out, P))
