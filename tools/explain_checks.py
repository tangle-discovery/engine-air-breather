"""Holds the words of every kind of part against its measured shape (called by tools/explain.py). A finding is a reason to look, not a proof: ray samples can miss a feature.
Finds: missing or thin fields; dimension values the finished shape does not show; numbers in the text that no field backs; jargon; sentences used by several kinds; words that claim events (tests, meetings); claims the shape contradicts."""
import re, collections, itertools
import numpy as np
from explain import TEXTS, NEED, FLOOR, FAILS, stem
JARGON = dict(plenum="collecting space", stator="fixed blades", impeller="pump wheel", inducer="first screw-shaped blades", volute="snail-shaped casing", manifold="collecting pipe", annulus="ring-shaped gap", annular="ring-shaped", regenerative="cooled by its own fuel", isogrid="triangle-pocketed wall", labyrinth="knife-edge seal",
              dovetail="flared root", turbopump="pump driven by a turbine", stoichiometric="exactly enough oxygen to burn the fuel", enthalpy="heat content", creep="slow stretch when hot", preload="squeeze", brazed="soldered with a strong metal", brazing="joining with a molten filler metal", cryogenic="very cold", gimbal="swivel", ferrule="end sleeve",
              isentropic="ideal", stagnation="brought to rest", ullage="gas space", cavitation="boiling in the inlet", conformal="shaped to fit", eigenfrequency="natural pitch", galling="metal seizing", mdot="flow", ISP="efficiency", chamfer="bevelled edge", tribology="friction", pintle="central pin", spall="flake", embrittlement="made brittle", embrittle="make brittle", sublimation="turning straight to gas", serrated="toothed", transpiration="sweating")
EVENT = re.compile(r"\b(we|was|were|has been|have been|been|bench[- ])\s*(tested|proven|tried|flown|fired|validated|verified|qualified|demonstrated|certified)\b|\b(flight|test)[- ]proven\b|\bhot[- ]fire|\bin (our|the) tests?\b|\bmeeting\b|\bcustomer\b", re.I)
MAKE = re.compile(r"\b(torque to|tighten to|weld(ed)? at \d|cure at|bake|sinter(ed)? at|heat[- ]treat|ignite|ignition sequence|spark|start sequence|chill[- ]?down|purge procedure)\b", re.I)
SHAPE = [(re.compile(r"\b(hollow|bore|tube|pipe|drilled|passages?|channels?|holes?|openings?)\b", re.I), "void", "says it has an opening or passage, but the shape has no hole through it and no facing inner walls")]
NUM = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(mm|kg|bar|K|m/s|rpm|MPa|kN|N|degrees|deg|°)?(?![\w])")
def _nums(v):
    if isinstance(v, bool) or v is None: return []
    if isinstance(v, (int, float)): return [float(v)]
    if isinstance(v, (list, tuple)): return [x for q in v for x in _nums(q)]
    if isinstance(v, dict): return [x for q in v.values() for x in _nums(q)]
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(v))]
def _near(x, C, rel, ab): C = np.asarray(C, float); return len(C) and bool((np.abs(C - x) <= np.maximum(ab, rel * abs(x))).any())
def dims(x, S, L, nb, measured=True):
    """[(name, value, verdict)] with verdict agrees / differs / cannot tell. S: shapes of the kind; L: its parts."""
    out = []; wall = np.concatenate([np.r_[s["wall_area"], s["wall_face"]] for s in S]) if S else np.array([]); void = np.concatenate([np.array(s["void"] or [0.]) for s in S]); box = [b for s in S for b in s["size"] + s["box"]]; rad = [r for s in S for q in s["radii"].values() for r in q]; xs = [np.array(s["xs"]) for s in S]; dx = np.unique(np.round(np.concatenate([(q[None, :300] - q[:300, None]).ravel() for q in xs]), 1)) if xs else np.array([]); dx = dx[dx > 0]
    rng = [abs(p["bbox"][3 + i] - p["bbox"][i]) for p in L for i in range(3)]; gaps = [g for p in L for g in nb[p["id"]].values() if .05 < g < 1]; ngen = max(s["genus"] for s in S)
    for k, v in x["dimensions"].items():
        for n in _nums(v) if not isinstance(v, str) else []:
            kl = k.lower(); ref = None
            if n == 0 or (n < .3 and "clear" not in kl and "wall" not in kl): verdict = "cannot tell"
            elif "clear" in kl or "gap" in kl: verdict = "cannot tell" if not measured else "agrees" if _near(n, gaps, .12, .06) or _near(n, void, .05, .05) or _near(2 * n, void, .03, .06) else "cannot tell" if n >= .6 else "differs"; ref = sorted({round(g, 2) for g in gaps})[:6]
            elif "wall" in kl or "thick" in kl or "web" in kl: verdict = "agrees" if (np.abs(wall - n) <= max(.12, .1 * n)).mean() > .004 else "differs"; ref = [round(float(q), 2) for q in np.percentile(wall, [5, 25, 50, 75])] if len(wall) else []
            elif "count" in kl or kl.startswith("n_") or "number" in kl or kl in ("holes", "blades", "vanes", "tubes", "bolts", "turns", "channels"): verdict = "agrees" if n in (len(L), ngen, ngen + 1, ngen - 1) else "cannot tell"; ref = dict(parts=len(L), through_holes=ngen)
            elif kl.endswith("_mm") or kl.endswith("mm"):
                pool = np.concatenate([np.asarray(q, float) for q in (box, rng, rad, 2 * np.asarray(rad), wall, void, dx) if len(q)]); half = re.search("bore|dia|bolt|hole|thread|pin|screw|hous", kl); verdict = "agrees" if _near(n, pool, .04 if half else .02, .15) else "differs"; ref = [round(float(q), 1) for q in pool[np.argsort(np.abs(pool - n))[:3]]]
            else: verdict = "cannot tell"
            if verdict == "differs" and "circle" in kl and len(L) > 2: C_ = [(np.array(p["bbox"][:3]) + p["bbox"][3:]) / 2 for p in L]; q = [float(np.hypot(c[1], c[2])) for c in C_]; g = {}; [g.setdefault(re.sub(r"_?\d+$", "", p["id"]), []).append(c) for p, c in zip(L, C_)]; q += [float(np.median(np.linalg.norm(np.array(v) - np.mean(v, 0), axis=1))) for v in g.values() if len(v) > 2]; verdict = "agrees" if _near(n, q + [2 * c for c in q], .03, .5) else verdict; ref = [round(c, 1) for c in sorted(set(q), key=lambda c: abs(c - n))[:3]]
            if verdict == "differs" and "length" in kl and len(void):                      # a bent pipe is longer than its box: metal volume over wall area
                q = []
                for s in S: b = [r for r in s["void"] if r > 4]; tw = np.median(s["wall_area"]) if s["wall_area"] else 0; q += [s["volume"] / (np.pi * tw * (np.median(b) + tw))] if b and tw else []
                verdict = "agrees" if _near(n, q + [sum(q)], .15, 1) else "cannot tell"; ref = [round(c) for c in q[:4]]
            out.append(dict(name=k, value=n, verdict=verdict, measured=ref))
    return out
def sentences(t): return [s.strip() for s in re.split(r"(?<=[.!?;])\s+", t or "") if len(s.strip()) > 25]
def norm(s): return re.sub(r"[^a-z ]", "", re.sub(r"\d+", "", s.lower())).strip()
def alltext(x): return " ".join([x[t] for t in TEXTS] + [str(r.get("option", "")) + ". " + str(r.get("why_not", "")) + "." for r in x["rejected"] if isinstance(r, dict)])
def report(out, K, SH, nb, kind, W, notes, pid, measured=True):
    R = {}; use = collections.defaultdict(set); have = collections.Counter(); full = 0; bags = {}
    for x in out:
        for s in {norm(s) for s in sentences(alltext(x))}: use[s].add(x["kind"])
    for x in out:
        L = K[x["kind"]]; S = list({(p["module"], p["proto"]): SH[p["module"], p["proto"]] for p in L}.values()); P = []; T = alltext(x); miss = []
        for f in NEED:
            v = x[f]
            if not v and v != 0: miss.append(f); continue
            if f in FLOOR and len(v) < FLOOR[f]: P.append(f"thin: {f} is only {len(v)} characters")
        if x["rejected"]:
            for r in x["rejected"]:
                if not (isinstance(r, dict) and r.get("option") and len(str(r.get("why_not", ""))) >= 25): P.append(f"thin: rejected option '{str(r.get('option') if isinstance(r, dict) else r)[:40]}' has no real reason")
        if x["how_it_fits"] and not FAILS.search(x["how_it_fits"]): P.append("thin: how_it_fits does not say what goes wrong without it")
        if miss: P.insert(0, "missing: " + ", ".join(miss))
        for f in NEED: have[f] += f not in miss
        D = dims(x, S, L, nb, measured); bad = [d for d in D if d["verdict"] == "differs"]
        for d in bad: P.append(f"dimension {d['name']} = {d['value']:g} not found in the shape (measured near: {d['measured']})")
        backed = [x["count"], x["variants"], x["mass_kg"], *x["size_mm"], *_nums(x["dimensions"]), x["measured"]["through_holes"], *[d for c in x["conditions"] for d in _nums(c.get("value"))], *[n for c in x["conditions"] for i in c.get("inputs", []) for n in _nums(i.get("value"))]]
        for g in NUM.finditer(re.sub(r"\b(Inconel|GRCop|alloy|steel|M|C|A|SP|Ti|6Al|4V)[- ]?\d[\w-]*|\b\d+C\b", "", " ".join(x[q] for q in TEXTS), flags=re.I)):
            n = float(g.group(1).replace(",", ".")); 
            if n > 3 and not 1900 < n < 2030 and not _near(n, backed, .06, .05) and not _near(n * 2, backed, .06, .05) and not _near(n / 2, backed, .06, .05): P.append(f"number '{g.group(0).strip()}' in the text is not backed by a dimension or a calculation")
        low = " " + T.lower() + " " + x["name"].lower() + " " + L[0]["function"].lower(); jar = sorted({w for w in JARGON if re.search(rf"\b{w.lower()}s?\b", low)}); 
        if jar: P.append("jargon: " + ", ".join(f"{w} ({JARGON[w]})" for w in jar))
        if EVENT.search(T): P.append(f"claims an event: '{EVENT.search(T).group(0)}'")
        if MAKE.search(T): P.append(f"tells how to make or run it: '{MAKE.search(T).group(0)}'")
        rep = [s for s in {norm(s) for s in sentences(T)} if len(use[s]) >= 3]
        if rep: P.append(f"boilerplate: {len(rep)} sentence(s) shared with {max(len(use[s]) for s in rep) - 1} other kinds: '{rep[0][:70]}'")
        for rx, what, msg in SHAPE:
            own = " ".join([x["purpose"], x["why_this_design"]]); g = re.search(r"\b(is|are|has|have|its|with|hollow)\b[^.]{0,40}\b(hollow|bore|drilled|passages?|channels?|holes?)\b", own, re.I)
            if g and max(s["genus"] for s in S) == 0 and max(s["void_share"] for s in S) < .15: P.append(f"shape: '{g.group(0)[:60]}' {msg}")
        tq = [q["value"] for q in x["conditions"] if q["what"] == "temperature" and q["value"] and not re.search("coldest|cold end", q["label"], re.I)]; g = re.search(r"(very |icy |liquid[- ])?cold (hydrogen|helium|gas)|liquid hydrogen|(stands|when|in the|very) cold\b", T + " " + L[0]["function"], re.I)
        if g and tq and min(tq) > 320 and not re.search("coldest|cold end", " ".join(q["label"] for q in x["conditions"]), re.I): P.append(f"untrue on paper: says '{g.group(0)}', but the calculation gives {min(tq):.0f} K ({min(tq) - 273:.0f} degrees Celsius) here")
        SY = dict(inconel=("nickel",), grcop=("copper",), titanium=("titanium",), aluminium=("alumin",), stainless=("stainless", "steel"), steel=("steel",), bearing=("steel",), nitride=("ceramic", "nitride"), zirconia=("zircon", "ceramic"), ceramic=("ceramic", "composite"), carbon=("carbon", "fibre", "composite"), niobium=("niobium",), bronze=("bronze", "copper"), graphite=("graphite", "carbon"), ptfe=("ptfe", "plastic", "polymer", "teflon"), polyimide=("plastic", "polyimide", "film", "orange"), foil=("foil", "silver", "gold"), glass=("glass",), cable=("cable", "silicone", "copper")); mw = {w for p in L for q, v in SY.items() if q in p["material"].lower() for w in v}
        if x["material_why"] and mw and not any(w in x["material_why"].lower() for w in mw) and not re.search(r"same (metal|material|alloy)", x["material_why"], re.I): P.append(f"material_why does not name the material actually used ({x['material']})")
        st = {stem(p["id"]) for p in L}
        if len(st) > 1 and len({p["material"] for p in L}) > 1: P.append("lumps parts of different materials")
        v = [s["volume"] for s in S]
        if len(st) > 1 and len(v) > 1 and max(v) > 2.5 * min(v): P.append(f"lumps very different shapes ({len(v)} shapes, largest {max(v) / min(v):.1f} times the smallest)")
        seats = (W.get(x["module"], {}).get(x["kind"].split(".", 1)[1], {}).get("assembly") or {}).get("seats_on") or []; tk = {t for p in L for t in nb[p["id"]] if nb[p["id"]][t] <= .08}; tf = {kind[t].split(".", 1)[1] for t in tk}
        for s in seats:
            if measured and s not in tk and s not in tf and not any(re.fullmatch(re.escape(s) + r".*", t) for t in tk | tf): P.append(f"says it seats on {s}, but no contact with it was measured")
        for q in x["conditions"]:
            if q.get("over_limit"): P.append(f"engineering: {q['label']} = {q['value']:g} {q['unit']}, {q['over_limit']}")
        full += not miss; R[x["kind"]] = dict(count=x["count"], first=x["first"], missing=miss, dimensions_checked=D, problems=P)
    near = []; keys = [(x["kind"], x[t], t) for x in out for t in ("purpose", "why_this_design") if len(x[t]) > 60]
    for a in keys: bags[a[0], a[2]] = set(norm(a[1]).split())
    for (a, A), (b, B) in itertools.combinations(bags.items(), 2):
        if a[1] == b[1] and len(A & B) > .8 * len(A | B): near.append([a[0], b[0], a[1]])
    n = len(out); parts = sum(x["count"] for x in out); c = lambda w: sum(any(p.startswith(w) for p in r["problems"]) for r in R.values()); allD = [d for r in R.values() for d in r["dimensions_checked"]]; cond = [q for x in out for q in x["conditions"]]
    return dict(summary=dict(parts=parts, kinds=n, kinds_with_every_field=full, parts_covered=sum(x["count"] for x in out if not R[x["kind"]]["missing"]), field_coverage={f: f"{have[f]} of {n}" for f in NEED}, kinds_without_any_finding=sum(not r["problems"] for r in R.values()), kinds_missing=c("missing"), kinds_thin=c("thin"), kinds_dimension_differs=c("dimension"), kinds_unbacked_numbers=c("number"), kinds_jargon=c("jargon"), kinds_boilerplate=c("boilerplate"), kinds_shape_claims=c("shape") + c("says it seats"), kinds_events=c("claims"), kinds_untrue_on_paper=c("untrue"), kinds_over_a_limit_on_paper=c("engineering"),
                             dimensions_agree=sum(d["verdict"] == "agrees" for d in allD), dimensions_differ=sum(d["verdict"] == "differs" for d in allD), dimensions_not_checkable=sum(d["verdict"] == "cannot tell" for d in allD), conditions_calculated=sum(q.get("value") is not None for q in cond), conditions_said_not_calculable=sum(q.get("value") is None for q in cond)),
                method="tools/explain_checks.py; a finding is a reason to look, not a proof", near_duplicates=near[:60], notes=notes, kinds=R)
