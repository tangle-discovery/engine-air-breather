"""Loads built parts from out/_cache as manifold solids in engine coordinates. Works in both Pythons."""
import os, json, numpy as np
from manifold3d import Manifold, Mesh
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = f"{R}/out/_cache"
def metas(mods=None):
    mods = mods or [m for m in os.listdir(C) if os.path.exists(f"{C}/{m}/meta.json")]; out = []
    for m in sorted(mods):
        if os.path.exists(f"{C}/{m}/meta.json"): out += json.load(open(f"{C}/{m}/meta.json"))["items"]
    return out
def _slot():
    """The machine is shared: at most 3 checks/builds and 1 long background job (film, whole-engine flood or assembly proof) at once; others wait here."""
    import sys, time, fcntl
    if os.environ.get("ENGINE_SLOT"): return
    a = " ".join(sys.argv[:1]); kind, n = ("shot", 0) if "shot" in a else ("leak", 1) if "flood" in a else ("asm", 1) if "assembly" in a else ("bg", 1) if any(k in a for k in ("film", "cuttest", "dbg", "transcripts")) else ("job", 3)
    os.environ["ENGINE_SLOT"] = kind
    if kind == "shot": return
    if kind == "bg": os.nice(10)
    d = f"{R}/run/scratch/slots"; os.makedirs(d, exist_ok=True)
    while True:
        for i in range(n):
            f = open(f"{d}/{kind}{i}", "w")
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); globals()["_HELD"] = f; return
            except OSError: f.close()
        time.sleep(1)
_slot()
_P = {}
def proto(mod, f):
    if (mod, f) not in _P: z = np.load(f"{C}/{mod}/{f}.npz"); _P[mod, f] = {k: z[k] for k in z.files}
    return _P[mod, f]
_S = {}
def solid(p, light=False):
    z = proto(p["module"], p["proto"]); a, b = ("lv", "lf") if light and "lv" in z else ("v", "f"); k = (p["module"], p["proto"], a)
    if k not in _S: _S[k] = Manifold(Mesh(z[a].astype(np.float32), z[b].astype(np.uint32)))
    return _S[k].transform(np.array(p["M"])[:3, :4])
