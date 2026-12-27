"""python tools/buildmod.py <module>  -> builds src/<module>.py, stores solids in out/_cache/<module>/, prints a summary. No checks."""
import sys, os, json, time, importlib, shutil, resource
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np
from manifold3d import Manifold, Error
def verts(m): q = m.to_mesh(); return np.asarray(q.vert_properties)[:, :3].astype(np.float64), np.asarray(q.tri_verts).astype(np.uint32)
def build(mod):
    from cad import Proto; from common import MATERIALS, GROUPS
    import cad
    t = time.time(); parts = importlib.import_module(mod).build(); d = f"{R}/out/_cache/{mod}"; tmp = d + ".new"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); protos, meta, bad = {}, [], []
    for p in parts:
        if isinstance(p.proto, Manifold): p.proto = Proto(p.proto)
        k = id(p.proto)
        if k not in protos:
            i = len(protos); s = p.proto.solid; v, f = verts(s); D = {"v": v, "f": f}; n = len([q for q in s.decompose() if abs(q.volume()) > 1e-3])
            if p.proto.light is not None: D["lv"], D["lf"] = verts(p.proto.light)
            if p.proto.heat is not None:
                D["heat"] = np.asarray(p.proto.heat(v), np.float32); 
                if "lv" in D: D["lheat"] = np.asarray(p.proto.heat(D["lv"]), np.float32)
            np.savez(f"{tmp}/p{i}.npz", **D); protos[k] = dict(file=f"p{i}", volume=float(s.volume()), tris=len(f), light_tris=len(D.get("lf", f)), bodies=n, finish=p.proto.finish, ok=s.status() == Error.NoError and s.volume() > 0, bb=[float(c) for c in s.bounding_box()])
        q = protos[k]; M = np.eye(4) if p.M is None else np.asarray(p.M, float); b = np.array(q["bb"]).reshape(2, 3); C = np.array([[b[i][0], b[j][1], b[l][2], 1] for i in (0, 1) for j in (0, 1) for l in (0, 1)]) @ M.T
        if not q["ok"]: bad.append((p.id, "not a valid solid"))
        if q["bodies"] != 1: bad.append((p.id, f"{q['bodies']} separate bodies"))
        if p.material not in MATERIALS: bad.append((p.id, "unknown material " + p.material))
        if p.group not in GROUPS: bad.append((p.id, "unknown group " + p.group))
        if not (p.name and p.function): bad.append((p.id, "no name or function"))
        if np.linalg.det(M[:3, :3]) < 0: bad.append((p.id, "mirrored placement (use a rotation)"))
        meta.append(dict(id=p.id, name=p.name, group=p.group, function=p.function, material=p.material, explode=[float(c) for c in p.explode], touches_declared=list(p.touches), cover=bool(p.cover), notes=p.notes, module=mod, proto=q["file"], M=M.tolist(),
                         volume_mm3=q["volume"], tris=q["tris"], light_tris=q["light_tris"], bodies=q["bodies"], finish=q["finish"], bbox=[float(c) for c in np.r_[C[:, :3].min(0), C[:, :3].max(0)]], valid=q["ok"] and q["bodies"] == 1))
    ids = [p["id"] for p in meta]; bad += [(i, "duplicate id") for i in {i for i in ids if ids.count(i) > 1}]
    S = dict(module=mod, parts=len(meta), protos=len(protos), unique_tris=sum(q["light_tris"] for q in protos.values()), drawn_tris=sum(p["light_tris"] for p in meta), seconds=round(time.time() - t, 1), peak_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, bad=bad)
    json.dump(dict(S, items=meta), open(f"{tmp}/meta.json", "w")); shutil.rmtree(d, ignore_errors=True); os.rename(tmp, d); return S
if __name__ == "__main__":
    S = build(sys.argv[1]); print(json.dumps({k: v for k, v in S.items() if k != "bad"})); [print("  BAD", b) for b in S["bad"][:40]]
