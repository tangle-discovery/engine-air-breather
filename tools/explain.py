"""The engine explains itself.   python3 tools/explain.py [--show <kind or part id>] [--todo] [--nogaps] [--mod <module>: only list what is wrong with this module, write nothing]      or from build.py, after it has written out/parts.json:  import explain; explain.run()
Joins, for every part:  the built shapes (out/_cache), the builders' reasons (why() in src/<module>.py, else src/why/<module>.json; gaps filled from src/why/extra/<module>.json), measured contacts and sizes (tools/check.py, tools/measure.py),
the assembly order (out/assembly.json, else the builder's own order) and calculated conditions (src/conditions.py, which takes its inputs from src/calcs.py).
Writes  out/parts.json        still a plain list, one record per part. Added: kind, count; the FIRST part of a kind carries the texts in "explain", the others carry "same_as": "<id of that first part>".
        out/kinds.json        a list with one entry per kind (the same texts, plus the ids of all its parts)
        checks/explain_report.json   what is missing, thin, repeated, in jargon, or disagrees with the measured shape."""
import sys, os, json, re, time, importlib, collections, itertools, hashlib
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np, solids, common
from common import ROOT, MATERIALS
REAL = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))                 # the project itself, also when build.py calls this from its frozen copy in out/_build
TEXTS = ("purpose", "how_it_fits", "why_this_design", "material_why"); NEED = TEXTS + ("rejected", "mass_kg", "size_mm", "dimensions", "conditions", "assembly_step"); FLOOR = dict(purpose=30, how_it_fits=80, why_this_design=70, material_why=40)
def _json(f, d=None):
    try: return json.load(open(f))
    except FileNotFoundError: return d
# ---------------------------------------------------------------- reasons
FAILS = re.compile(r"without|otherwise|\bif\b|would|fail|leak|lose|loses|lost|could not|cannot|break|rattle|drift|burn through|come loose|starve|rub|unless|stops? the|instead of", re.I)
def weak(f, v): return not v or (f in FLOOR and len(v) < FLOOR[f]) or (f == "how_it_fits" and not FAILS.search(v))
def why_of(m):
    """why() of a module; remembered under a hash of its sources, because some modules build geometry to answer."""
    todo, seen = [m, "cad", "layout", "common"], {}
    while todo:
        q = todo.pop(); f = f"{R}/src/{q}.py"
        if q in seen or not os.path.exists(f): continue
        s = open(f).read(); seen[q] = s; todo += re.findall(r"\w+", " ".join(re.findall(r"(?:^|;)\s*(?:import|from)\s+([\w, ]+)", s, re.M)))
    if "def why" not in seen.get(m, ""): return None
    h = hashlib.sha1("".join(k + seen[k] for k in sorted(seen)).encode()).hexdigest()[:16]; F = f"{REAL}/run/scratch/explain/why_{m}.json"; old = _json(F) or {}
    if old.get("hash") != h:
        w = importlib.import_module(m).why(); old = dict(hash=h, why=json.loads(json.dumps(w, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))); json.dump(old, open(f"{F}.{os.getpid()}", "w")); os.replace(f"{F}.{os.getpid()}", F)
    return old["why"]
def reasons(mods, notes):
    """{module: {family: entry}} : the builder's words win; extra/<module>.json fills holes and thin fields, and replaces a field only when it lists it under "override" with the reason."""
    W = {}
    for m in mods:
        J = _json(f"{ROOT}/src/why/{m}.json") or _json(f"{REAL}/src/why/{m}.json") or {}; w = None
        try: w = why_of(m)
        except Exception as e: notes.append(f"{m}: why() failed ({type(e).__name__}: {str(e)[:120]}), the json was used")
        if w and J and w != J: notes.append(f"{m}: src/why/{m}.json is older than why() in the code; the code was used")
        w = {k: dict(v, source=f"src/{m}.py") for k, v in (w or J).items() if isinstance(v, dict)}; X = _json(f"{REAL}/src/why/extra/{m}.json") or {}
        for k, x in X.items():
            if x.get("parent") in w: x = {**{f: w[x["parent"]][f] for f in ("assembly", "conditions_wanted") if f in w[x["parent"]]}, **x}
            e = w.setdefault(k, dict(source=f"src/why/extra/{m}.json")); o = x.get("override", {}); filled = [f for f in x if f not in ("override", "match", "split", "parent") and (weak(f, e.get(f)) or f in o)]
            if "match" in x and ("match" not in e or "match" in o): e["match"] = x["match"]
            for f in filled: e[f] = {**(e.get(f) or {}), **x[f]} if f == "dimensions" and "dimensions" not in o else x[f]
            if x.get("split"): e["split"] = True
            if filled and e["source"] != f"src/why/extra/{m}.json": e["filled_by_explain"] = filled
        W[m] = w
    return W
def stem(i): return re.sub(r"_+", "_", re.sub(r"(?<=_)\d+(?=_|$)|(?<=[a-z]{3})\d+(?=_|$)", "", i)).strip("_")
def families(P, W, notes):
    """kind of every part. A part no entry claims gets the family of its own id without the numbers, marked as missing."""
    K = collections.OrderedDict(); taken = {}
    for m, w in W.items():
        ids = [p["id"] for p in P if p["module"] == m]
        for f, e in sorted(w.items(), key=lambda q: not q[1].get("split")):                # entries split off from a mixed family choose first
            try: rx = re.compile(e.get("match") or re.escape(f) + r"(_\d+)*"); hit = [i for i in ids if rx.fullmatch(i)] or [i for i in ids if rx.search(i)]
            except re.error as x: notes.append(f"{m}.{f}: match is not a valid pattern ({x})"); hit = []
            if not hit: notes.append(f"{m}.{f}: matches no built part"); continue
            if not e.get("split") and all(w.get(taken.get(i, ".").split(".", 1)[1], {}).get("split") for i in hit): continue             # every part of this family has its own entry now
            for i in hit:
                if i in taken and w.get(taken[i].split(".", 1)[1], {}).get("split"): continue
                if i in taken: notes.append(f"{i}: claimed by {taken[i]} and by {m}.{f}")
                else: taken[i] = f"{m}.{f}"
    for p in P: k = taken.get(p["id"]) or f"{p['module']}.{stem(p['id'])}"; K.setdefault(k, []).append(p)
    return K, set(taken.values())
# ---------------------------------------------------------------- words
def common_name(L):
    n = [re.sub(r"\s+", " ", re.sub(r"\b(no\.?|number)?\s*\d+(\s*of\s*\d+)?\b", "", p["name"], flags=re.I)).strip(" ,-()") for p in L]; return collections.Counter(n).most_common(1)[0][0] if len(L) > 1 else L[0]["name"]
DIRW = {(1, 0): "the rear", (-1, 0): "the front"}
def direction(a, p):
    if isinstance(a, str): return a
    try: d = np.array(a, float); d /= np.linalg.norm(d)
    except Exception: return ""
    b = np.array(p["bbox"]); c = (b[:3] + b[3:]) / 2; r = np.hypot(c[1], c[2]); u = np.array([0, c[1], c[2]]) / r if r > 20 else None
    if abs(d[0]) > .85: return "the rear" if d[0] > 0 else "the front"
    if u is not None and d @ u > .8: return "outside, moving in towards the engine axis"
    if u is not None and d @ u < -.8: return "inside, moving outwards"
    return "above" if d[2] > .8 else "below" if d[2] < -.8 else "the side"
def steps_file():
    """out/assembly.json by the assembly engineer: accepts a list of steps, or a dict holding one, each naming its parts. Returns {part id: step}."""
    J = _json(f"{ROOT}/out/assembly.json"); S = {}
    if not J: return S, None
    L = J if isinstance(J, list) else next((J[k] for k in ("steps", "sequence", "order", "assembly") if isinstance(J.get(k), list)), [dict(v, id=k) for k, v in J.items() if isinstance(v, dict)])
    for n, s in enumerate(L):
        if isinstance(s, str): S.setdefault(s, dict(step=n + 1)); continue
        ids = s.get("parts") or s.get("ids") or s.get("part_ids") or [s.get("id") or s.get("part")]
        for i in ([ids] if isinstance(ids, str) else ids):
            i = i.get("id") if isinstance(i, dict) else i
            if i: S.setdefault(i, dict(s, step=s.get("step", s.get("n", n + 1)), _of=len(L)))
    return S, len(L)
def assembly_step(L, e, S, total, names):
    a = e.get("assembly") or {}; got = [S[p["id"]] for p in L if p["id"] in S]; seats = [names.get(s, s) for s in (a.get("seats_on") or [])]; o = {}
    words = " ".join(filter(None, [f"Comes in from {direction(a['arrives_from'], L[0])}" if a.get("arrives_from") else "", f"and seats on {', '.join(dict.fromkeys(seats))}" if seats else ""])).strip(); words = words[:1].upper() + words[1:] + "." if words else ""
    if a.get("bench"): words += f" It is built into the {str(a['bench']).replace('_', ' ')} on the bench first."
    if got: n = [g["step"] for g in got if isinstance(g.get("step"), (int, float))]; o = dict(step=min(n) if n else None, last_step=max(n) if n else None, of=total, text=next((g[k] for g in got[:1] for k in ("text", "sentence", "caption", "why", "note") if isinstance(g.get(k), str)), "") or words, source="out/assembly.json")
    elif a: o = dict(order_in_module=a.get("order"), text=words, source="builder's own order; not yet confirmed by the assembly check")
    return {k: v for k, v in o.items() if v not in (None, "")}
def resolve(D, L, S, nb):
    """Dimensions given as a word are read off the finished shape: size:0/1/2 (longest first), wall, thin, bore (smallest round hole), hole (main opening), holes, count, gap."""
    s = S[0]; g = [q for p in L for q in nb[p["id"]].values() if .08 < q < 1]
    def one(v):
        if not isinstance(v, str): return v
        w = sorted(s["wall_area"]); o = [q for q in s["void"] if q > 3]; r = [q for q in s["radii"]["mid"] if q > .5]
        try: return {"size": lambda: round(s["size"][int(v[-1])], 1), "wall": lambda: round(w[len(w) // 2], 2), "thin": lambda: round(w[len(w) // 20], 2), "bore": lambda: round(2 * r[0], 1), "hole": lambda: round(2 * conditions_bore(s, w[len(w) // 2]), 1), "holes": lambda: s["genus"], "count": lambda: len(L), "gap": lambda: round(min(g), 2)}[v.split(":")[0]]()
        except KeyError: return v
        except Exception: return None
    o = {k: one(v) for k, v in D.items()}; return {k: v for k, v in o.items() if v is not None}
def conditions_bore(s, w): import conditions; return conditions.bore(s, w).x
# ---------------------------------------------------------------- run
def run(parts=None, measure=True, write=True, own=None):
    t0 = time.time(); T = {}; lap = lambda n: T.__setitem__(n, round(time.time() - t0 - sum(T.values()), 1)); notes = []; items = solids.metas(sorted(m for m in os.listdir(solids.C) if "." not in m)); pid = {p["id"]: p for p in items}; F = f"{ROOT}/out/parts.json"; parts = parts if parts is not None else _json(F, [])
    if {p["id"] for p in parts} != set(pid) or any(abs(p["volume_mm3"] - pid[p["id"]]["volume_mm3"]) > .02 for p in parts):         # no parts.json yet, or an older one: make plain records from the built shapes, keep what the picture engineer worked out where it still applies
        old = {p["id"]: p for p in parts}; notes.append(f"out/parts.json did not match the built shapes ({len(old)} against {len(pid)} parts): records made here; build.py replaces them"); parts = []
        for p in items:
            q = old.get(p["id"], {}); rho, col, *_ = MATERIALS[p["material"]]; e = q.get("explode", p["explode"]); n = float(np.linalg.norm(e))
            parts.append(dict(id=p["id"], name=p["name"], group=p["group"], function=p["function"], material=p["material"], colour=list(col), column=q.get("column", p["module"]), explode=e, touches=None, mass_kg=round(p["volume_mm3"] * 1e-9 * rho, 5), volume_mm3=round(p["volume_mm3"], 2), bbox=[round(c, 2) for c in p["bbox"]], module=p["module"], notes=p["notes"],
                              explode_distance_mm=round(n, 1), explode_direction=[round(c / (n or 1), 4) for c in e], cover=p["cover"], finish=p.get("finish", "")))
    rec = {p["id"]: p for p in parts}; items = [pid[p["id"]] for p in parts]; mods = sorted({p["module"] for p in items}); lap("read"); W = reasons(mods, notes); lap("reasons"); K, known = families(items, W, notes); kind = {p["id"]: k for k, L in K.items() for p in L}
    import measure as ME, explain_checks as EC, conditions
    SH = ME.shapes(items); lap("shapes"); gap, fresh = ME.gaps(items, own=own) if measure else ({}, dict(pairs=0)); nb = collections.defaultdict(dict); lap("contacts")
    for (a, b), (v, g) in gap.items():
        if v is not None: nb[a][b] = nb[b][a] = g
    for p in parts:
        if p.get("touches") is None or (measure and not p["touches"]): p["touches"] = sorted(b for b, g in nb[p["id"]].items() if g <= .08)
    names = {k: common_name(L) for k, L in K.items()}; fam = {}; [fam.setdefault(k.split(".", 1)[1], names[k]) for k in K]; fam.update({i: pid[i]["name"] for i in pid}); S, total = steps_file(); out = []; ctx = conditions.Context(); ctx.items, ctx.shapes = items, [SH[p["module"], p["proto"]] for p in items]
    for k, L in K.items():
        m, f = k.split(".", 1); e = W.get(m, {}).get(f, {}) if k in known else {}; ids = [p["id"] for p in L]; sh = [SH[p["module"], p["proto"]] for p in L]; M = [rec[i]["mass_kg"] for i in ids]; r = lambda x: float(f"{x:.4g}")
        tk = collections.Counter(kind[q] for i in ids for q in rec[i]["touches"] if q in kind); near = sorted({round(g, 2) for i in ids for q, g in nb[i].items() if .08 < g < 1}); w = sorted(sh[0]["wall_area"]); q = lambda s: r(w[int(s * (len(w) - 1))]) if w else None
        x = dict(kind=k, name=names[k], module=m, group=L[0]["group"], count=len(L), first=ids[0], material=" / ".join(dict.fromkeys(p["material"] for p in L)), purpose=e.get("purpose", ""), how_it_fits=e.get("how_it_fits", ""), why_this_design=e.get("why_this_design", ""), rejected=e.get("rejected") or [], material_why=e.get("material_why", ""),
                 mass_kg=r(M[0]), mass_all_kg=r(sum(M)), size_mm=[round(c, 1) for c in sh[0]["size"]], dimensions=resolve(e.get("dimensions") or {}, L, sh, nb), variants=len({(p["module"], p["proto"]) for p in L}), touches_kinds={names[a] + f" ({a})": n for a, n in tk.most_common()}, gaps_mm=near[:8],
                 measured=dict(how="rays through the finished shape", wall_thin_mm=q(.05), wall_typical_mm=q(.5), through_holes=max(0, sh[0]["genus"]), solid_share_of_outline=round(sh[0]["fill"], 3)), words_from=e.get("source", "nobody yet"), assembly_step=assembly_step(L, e, S, total, fam))
        if len(set(M)) > 1: x["mass_range_kg"] = [r(min(M)), r(max(M))]; z = np.array([s["size"] for s in sh]); x["size_range_mm"] = [np.round(z.min(0), 1).tolist(), np.round(z.max(0), 1).tolist()]
        try: x["conditions"] = conditions.of(x, e, L, [SH[p["module"], p["proto"]] for p in L], ctx)
        except Exception as z: x["conditions"] = []; notes.append(f"{k}: conditions failed ({type(z).__name__}: {str(z)[:140]})")
        out.append(x)
    lap("conditions"); rep = EC.report(out, K, SH, nb, kind, W, notes, pid, measure); rep["seconds"] = round(time.time() - t0, 1); rep["pairs"] = fresh; lap("checks"); rep["timings_s"] = T; rep["shapes_not_measured_yet"] = sum(bool(s.get("unmeasured")) for s in SH.values()); by = {x["kind"]: x for x in out}
    for x in out: x["problems"] = rep["kinds"][x["kind"]]["problems"]
    EXP = ("purpose", "how_it_fits", "why_this_design", "rejected", "material_why", "mass_kg", "size_mm", "dimensions", "conditions", "assembly_step", "touches_kinds", "gaps_mm", "measured", "variants", "mass_range_kg", "size_range_mm", "words_from")
    for p in parts:
        x = by[kind[p["id"]]]; [p.pop(k, None) for k in ("explain", "same_as", "kind", "count")]; p["kind"], p["count"] = x["kind"], x["count"]
        if p["id"] == x["first"]: p["explain"] = {k: x[k] for k in EXP if k in x}
        else: p["same_as"] = x["first"]
    if write:
        dump = lambda o, f: (json.dump(o, open(f"{f}.{os.getpid()}", "w"), indent=1, default=float), os.replace(f"{f}.{os.getpid()}", f)); os.makedirs(f"{ROOT}/checks", exist_ok=True)
        dump(parts, F); dump([dict({k: v for k, v in x.items() if k != "problems"}, parts=[p["id"] for p in K[x["kind"]]]) for x in out], f"{ROOT}/out/kinds.json"); dump(rep, f"{ROOT}/checks/explain_report.json")
        if os.path.realpath(ROOT) != REAL: import shutil; shutil.copy(f"{ROOT}/out/kinds.json", f"{REAL}/out/kinds.json")
    return dict(rep, out=out)
if __name__ == "__main__":
    A = sys.argv[1:]; own = set(A[A.index("--mod") + 1].split(",")) if "--mod" in A else None; r = run(measure="--nogaps" not in A, own=own, write=own is None); print(json.dumps(r["summary"], indent=1)); print("  seconds", r["seconds"], r["timings_s"], "pairs", r["pairs"], "shapes left", r["shapes_not_measured_yet"]); [print("  note", n) for n in r["notes"][:40]]
    if "--show" in A:
        q = A[A.index("--show") + 1]; [print(json.dumps(x, indent=1, default=float)) for x in r["out"] if re.search(q, x["kind"]) or q in x["first"]]
    if "--todo" in A or own: [print(f"{k:42s} x{v['count']:<4d}", "; ".join(v["problems"])[:230]) for k, v in r["kinds"].items() if v["problems"] and (not own or k.split(".")[0] in own)]
