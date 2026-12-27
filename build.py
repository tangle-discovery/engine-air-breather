#!/usr/bin/env python3
"""One command:  python3 build.py v1 --note "what changed" [--render]        (--dry: no version number, archive or event; --assembly: also the slow assembly-order study; --force: rebuild everything; --mods a,b: only these; --noflood)
1 freezes the sources into out/_build/ (so nobody's half-saved edit gets in), 2 builds every module, two at a time, skipping those whose sources did not change (hash of the module, cad, layout, common and whatever it imports),
3 checks the whole engine (valid closed solids, overlaps, declared contacts, loose parts, leaks, estimates), 4 arranges the exploded view, 5 writes out/parts.json, out/engine.glb, versions/<v>.glb, checks/report.json, with --render versions/<v>.png, and one event line.
It finishes and reports honestly when a check or a module fails: a module that does not build is shown at its last good state (or left out) and named in the report."""
import sys, os, json, time, subprocess, shutil, glob, collections, hashlib, re, argparse, traceback
R = os.path.dirname(os.path.abspath(__file__)); B = f"{R}/out/_build"; PY = sys.executable
from concurrent.futures import ThreadPoolExecutor
a = argparse.ArgumentParser(); a.add_argument("version", nargs="?"); a.add_argument("--note", default=""); a.add_argument("--mods", default=""); [a.add_argument("--" + k, action="store_true") for k in ("render", "dry", "force", "noflood", "assembly")]; o = a.parse_args()
os.makedirs(f"{B}/src", exist_ok=True); os.makedirs(f"{B}/out/_cache", exist_ok=True); os.environ["ENGINE_ROOT"] = R; os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
if not os.path.islink(f"{B}/tools"): os.symlink(f"{R}/tools", f"{B}/tools")
for d in ("run", "checks", "versions"):
    if not os.path.islink(f"{B}/{d}"): os.symlink(f"{R}/{d}", f"{B}/{d}")
for f in glob.glob(f"{B}/src/*.py"): os.remove(f)
for f in glob.glob(f"{R}/src/*"):
    if os.path.isfile(f): shutil.copy2(f, f"{B}/src/")
    elif os.path.basename(f) != "__pycache__": shutil.rmtree(f"{B}/src/{os.path.basename(f)}", ignore_errors=True); shutil.copytree(f, f"{B}/src/{os.path.basename(f)}")
sys.path[:0] = [f"{B}/src", f"{B}/tools"]
import numpy as np
import common, layout
from common import MATERIALS, log_event
def src_hash(m):
    """Hash of the module and every file of ours it imports, however deep."""
    todo, seen = [m, "cad", "layout", "common"], {}
    while todo:
        q = todo.pop(); f = f"{B}/src/{q}.py"
        if q in seen or not os.path.exists(f): continue
        t = open(f).read(); seen[q] = t; todo += [w for line in re.findall(r"(?:^|;)\s*(?:import|from)\s+([\w, ]+)", t, re.M) for w in re.findall(r"\w+", line.split(" import ")[0])]
    return hashlib.sha256(("".join(k + seen[k] for k in sorted(seen)) + open(f"{R}/tools/buildmod.py").read()).encode()).hexdigest()[:16]
def build_one(m):
    h = src_hash(m); mf = f"{B}/out/_cache/{m}/meta.json"; hf = f"{B}/out/_cache/{m}/hash"; t = time.time()
    if not o.force and os.path.exists(hf) and open(hf).read() == h: return m, dict(ok=True, cached=True, hash=h)
    try: r = subprocess.run([PY, f"{B}/tools/buildmod.py", m], cwd=B, capture_output=True, text=True, timeout=900); err = "" if r.returncode == 0 else (r.stderr.strip() or f"exit code {r.returncode}").splitlines()[-1][-400:]
    except subprocess.TimeoutExpired: err = "took longer than 900 s"
    if not err: open(hf, "w").write(h); return m, dict(ok=True, cached=False, hash=h, seconds=round(time.time() - t, 1))
    return m, dict(ok=False, error=err, seconds=round(time.time() - t, 1), shown="last good state" if os.path.exists(mf) else "left out")
def main():
    v = o.version or common.version(); T0 = time.time(); Q = dict(version=v, note=o.note, timings_s={}, modules={}); TM = Q["timings_s"]
    if not o.dry: os.makedirs(f"{R}/run", exist_ok=True); open(f"{R}/run/VERSION", "w").write(v)
    def stage(name, f, bad):
        """Runs one stage; if it crashes the build goes on and the report says so."""
        t = time.time()
        try: r = f()
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt): raise
            r = bad(e) if callable(bad) else bad; Q.setdefault("crashed", {})[name] = traceback.format_exc()[-900:]; print(f"  {name} CRASHED: {e}")
        TM[name] = round(time.time() - t, 1); return r
    want = o.mods.split(",") if o.mods else layout.MODULES; have = [m for m in want if os.path.exists(f"{B}/src/{m}.py")]; Q["modules_missing"] = [m for m in want if m not in have]
    def mods():
        with ThreadPoolExecutor(2) as ex: return dict(ex.map(build_one, have))
    Q["modules"] = stage("build", mods, {})
    for m in glob.glob(f"{B}/out/_cache/*/"):                             # a module that no longer exists must not linger in the engine
        if os.path.basename(m[:-1]) not in have: shutil.rmtree(m, ignore_errors=True)
    for m, s in Q["modules"].items():
        if os.path.exists(f"{B}/out/_cache/{m}/meta.json"): d = json.load(open(f"{B}/out/_cache/{m}/meta.json")); s.update({k: d[k] for k in ("parts", "protos", "unique_tris", "drawn_tris", "peak_MB", "seconds")})
        print(f"  {m:10s}", "ok" if s["ok"] else "FAILED (" + s["shown"] + ") " + s["error"][-160:], "" if not s.get("cached") else "(unchanged)", s.get("parts", 0), "parts", s.get("unique_tris", 0), "unique triangles", s.get("seconds", ""), "s")
        if not s["ok"] and not o.dry: log_event("build", m, "build_module", "FAILED: " + s["error"][-300:], v)
    import solids, check, glb, explode, pairs
    P = solids.metas([m for m in have]); ids = {p["id"] for p in P}
    if not P: sys.exit("no module could be built, nothing to report")
    cnt = collections.Counter(p["id"] for p in P); dup = sorted(i for i, n in cnt.items() if n > 1)
    if dup:                                                                # an id must be unique across modules: the later one is renamed so that nothing disappears, and it is reported
        seen = collections.Counter()
        for p in P:
            seen[p["id"]] += 1
            if seen[p["id"]] > 1: p["id"] += f"__{p['module']}{seen[p['id']]}"
        ids = {p["id"] for p in P}
    invalid = [p["id"] for p in P if not p["valid"]]; text = [p["id"] for p in P if not (p["name"] and p["function"] and p["group"] in common.GROUPS and p["material"] in MATERIALS)]
    C = stage("contacts", lambda: pairs.contacts(P, store=f"{B}/pairs.json"), None); pid = {p["id"]: p for p in P}
    if C:
        gap, touch = C["gap"], C["touching"]; dec = {tuple(sorted((p["id"], q))) for p in P for q in p["touches_declared"] if q in ids}; key = lambda k: (round(gap[k], 3) if k in gap and gap[k] < 1 else "over 1 mm" if k in gap else "over 0.15 mm (boxes apart)")
        gaps = [dict(a=k[0], b=k[1], gap_mm=key(k)) for k in sorted(dec) if k not in touch]; unknown = sorted({f"{p['id']} -> {q}" for p in P for q in p["touches_declared"] if q not in ids}); comps, nb = check.loose(P, touch); loose = [sorted(c) for c in comps[1:]]
        for p in P: p["touches"] = sorted(nb[p["id"]])                     # measured, not declared
        Q["solids"] = dict(parts=len(P), invalid=invalid, duplicate_ids=dup, missing_text=text, passed=not (invalid or dup or text))
        Q["overlaps"] = dict(limit_mm3=check.OVER, pairs_tested=C["pairs"], list=[dict(a=x, b=y, volume_mm3=q) for x, y, q in C["overlaps"]], errors=C["errors"], passed=not (C["overlaps"] or C["errors"]))
        Q["contacts"] = dict(limit_mm=check.TOUCH, measured=len(touch), declared=len(dec), declared_but_not_touching=gaps, declared_unknown_ids=unknown, passed=not (gaps or unknown)); Q["loose"] = dict(clusters=len(loose), parts=sum(map(len, loose)), list=[c[:12] for c in loose], passed=not loose)
    else:
        for p in P: p["touches"] = []
        gaps = loose = []; Q["solids"] = dict(parts=len(P), invalid=invalid, duplicate_ids=dup, missing_text=text, passed=not (invalid or dup or text)); Q["overlaps"] = Q["contacts"] = Q["loose"] = dict(passed=False, note="the contact check crashed: not tested")
    # --- leaks and estimates belong to the analysis engineer; they are called if present
    def flood():
        import flood as F
        if hasattr(F, "engine"):
            r = F.engine(None); r = r if isinstance(r, dict) else dict(passed=None, result=str(r)[:4000])
            try: F.save(r)                                                  # full detail in its own file
            except Exception as e: r["not_saved"] = str(e)[:200]
            return {k: x for k, x in r.items() if k[0] != "_"}
        j = f"{B}/flood.json"; r = subprocess.run([PY, f"{B}/tools/flood.py"], cwd=B, capture_output=True, text=True, timeout=1500); return dict(passed=r.returncode == 0 and "FAIL" not in r.stdout, output=r.stdout[-6000:], error=r.stderr[-800:])
    Q["leaks"] = dict(passed=False, note="not run (--noflood)") if o.noflood else stage("leaks", flood, lambda e: dict(passed=False, note="crashed: " + str(e)[:300])) if os.path.exists(f"{R}/tools/flood.py") else dict(passed=False, note="no leak check present: not tested")
    def calc():
        import calcs; K = calcs.run(); json.dump(K, open(f"{R}/checks/calcs.json", "w"), indent=1, default=float); return dict(status="calculated, not tested", file="checks/calcs.json", metrics=K.get("metrics"), limitations=K.get("limitations"))
    Q["estimates"] = stage("estimates", calc, lambda e: dict(note="crashed: " + str(e)[:300])) if os.path.exists(f"{B}/src/calcs.py") else dict(note="no estimates present")
    Q["exploded_view"] = stage("explode", lambda: explode.apply(P), lambda e: dict(passed=False, note=str(e)[:300]))
    # --- parts list
    out = []
    for p in P:
        rho, col, *_ = MATERIALS[p["material"]]; p["mass_kg"] = round(p["volume_mm3"] * 1e-9 * rho, 5); e = p["explode"]; n = float(np.linalg.norm(e))
        out.append(dict(id=p["id"], name=p["name"], group=p["group"], function=p["function"], material=p["material"], colour=list(col), column=p.get("column", p["module"]), explode=[round(float(c), 1) for c in e], touches=p["touches"], mass_kg=p["mass_kg"], volume_mm3=round(p["volume_mm3"], 2), bbox=[round(c, 2) for c in p["bbox"]], module=p["module"], notes=p["notes"], explode_distance_mm=round(n, 1), explode_direction=[round(c / (n or 1), 4) for c in e], cover=p["cover"], finish=p.get("finish", "")))
    json.dump(out, open(f"{R}/out/parts.json", "w"), indent=1)
    json.dump({p["id"]: p["explode"] for p in P}, open(f"{B}/out/_cache/explode.json", "w")); shutil.copy(f"{B}/out/_cache/explode.json", f"{R}/out/explode.json")
    # --- texts and studies by other engineers: each runs in its own process on the frozen copy, and a failure is only reported
    def extra(code, files, limit):
        shutil.copy(f"{R}/out/parts.json", f"{B}/out/parts.json"); t = time.time() - 1; r = subprocess.run([PY, "-c", f"import sys; sys.path[:0] = [{B + '/src'!r}, {B + '/tools'!r}]\n{code}"], cwd=B, capture_output=True, text=True, timeout=limit, env=dict(os.environ, ENGINE_ROOT=B)); got = []
        for f in files:
            if r.returncode == 0 and os.path.exists(f"{B}/out/{f}") and os.path.getmtime(f"{B}/out/{f}") >= t: shutil.copy(f"{B}/out/{f}", f"{R}/out/{f}"); got.append(f)
        return dict(passed=r.returncode == 0 and got == files, wrote=got, output=r.stdout[-400:], error=r.stderr[-600:])
    script = lambda f: f"import runpy; sys.argv = [{f!r}]; runpy.run_path({B + '/tools/' + f!r}, run_name='__main__')"
    for name, code, files, limit, on in (("explain", "import explain; explain.run()", ["parts.json"], 300, True), ("assembly", script("assembly.py"), ["assembly.json"], 3600, o.assembly)):
        if on and os.path.exists(f"{R}/tools/{name}.py"):
            q = Q.setdefault("extras", {})[name] = stage(name, lambda: extra(code, files, limit), lambda e: dict(passed=False, error=str(e)[:300])); print(f"  {name:10s}", "ok" if q["passed"] else "FAILED " + q.get("error", "")[-200:])
    # --- GLB
    def model(path, limit, tol): r = glb.write(path, P, limit, tol); c = glb.check(path, P, limit); return dict(r, limit_MB=limit, check=c, passed=c["passed"])
    Q["glb"] = stage("glb", lambda: model(f"{R}/out/engine.glb", 25.0, 0.0), lambda e: dict(passed=False, note=str(e)[:300])); os.makedirs(f"{R}/versions", exist_ok=True)
    if not o.dry: Q["glb_light"] = stage("glb_light", lambda: model(f"{R}/versions/{v}.glb", 10.0, .15), lambda e: dict(passed=False, note=str(e)[:300]))
    if o.render:
        def pic(): f = f"{R}/versions/{v}.png" if not o.dry else f"{R}/run/looks/dry.png"; r = subprocess.run([f"{B}/tools/shot", "--nocover", "--w", "1600", "--spp", "64", "--o", f], cwd=B, capture_output=True, text=True, timeout=1800); return dict(file=f if os.path.exists(f) else None, passed=r.returncode == 0 and os.path.exists(f), output=(r.stdout + r.stderr)[-300:])
        Q["picture"] = stage("picture", pic, lambda e: dict(passed=False, note=str(e)[:300]))
    TM["total"] = round(time.time() - T0, 1); G = Q["glb"]; nov = len(Q["overlaps"].get("list", [])) if C else None
    S = dict(parts=len(P), mass_kg=round(sum(p["mass_kg"] for p in P), 1), invalid=len(invalid), overlaps=nov, gaps=len(gaps) if C else None, loose_parts=sum(map(len, loose)) if C else None, leaks_passed=Q["leaks"].get("passed"), unique_triangles=G.get("unique_triangles"), triangles=G.get("drawn_triangles"), glb_MB=G.get("MB"), glb_ok=G.get("passed"),
             modules_missing=Q["modules_missing"], modules_failed=[m for m, s in Q["modules"].items() if not s["ok"]], extras_failed=[k for k, x in Q.get("extras", {}).items() if not x["passed"]], seconds=TM["total"])
    S["all_passed"] = bool(C and not (S["invalid"] or S["overlaps"] or S["gaps"] or S["loose_parts"] or dup or text or S["modules_missing"] or S["modules_failed"] or S["extras_failed"] or Q.get("crashed")) and all(Q[k].get("passed") for k in ("solids", "overlaps", "contacts", "loose", "leaks", "glb", "exploded_view"))); Q["summary"] = S
    os.makedirs(f"{R}/checks", exist_ok=True); json.dump(Q, open(f"{R}/checks/report.json" if not o.dry else f"{B}/report_dry.json", "w"), indent=1, default=lambda x: sorted(x) if isinstance(x, set) else float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else str(x))
    if not o.dry:
        log_event("build", "engine", "version_result", f"{len(P)} parts, {len(invalid)} invalid, {S['overlaps']} overlaps, {S['gaps']} gaps, {S['loose_parts']} loose parts; leak check {'passed' if S['leaks_passed'] else 'NOT passed'}; GLB {S['glb_MB']} MB; failed modules {S['modules_failed']}, missing {S['modules_missing']}", v, note=o.note, metrics=S)
    print(json.dumps(S, indent=1)); print("timings (s)", TM)
    for k in ("overlaps", "contacts", "loose"):
        L = Q[k].get("list") or Q[k].get("declared_but_not_touching") or []; [print("  ", k, x) for x in L[:12]]
if __name__ == "__main__": main()
