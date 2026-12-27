"""python3 tools/test_checks.py   proves the checkers catch faults: each case is a small known-good or deliberately broken model.  Writes checks/test_checks.json.
Flood: good pipe, holed pipe (two holes), blocked port, two fluids joined through a thin wall defect, wall thinner than the step, running gap. check.py: overlap, floating part, missing contact. walls and clearance too."""
import os, sys, json, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np, cad, flood
from manifold3d import Manifold
H = .5
def tri(m): q = m.to_mesh(); return np.asarray(q.vert_properties)[:, :3].astype(float), np.asarray(q.tri_verts).astype(np.int64)
def go(parts, chains, plugs=(), **k):
    q = lambda p: Manifold.cube((.02, .02, .02), True).translate(tuple(map(float, p)))
    metas = [dict(id=i, bbox=list(m.bounding_box()), _gap=(lambda p, m=m: m.min_gap(q(p), 25.0))) for i, m in parts.items()]
    return flood.flood([(i, *tri(m)) for i, m in parts.items()] + [(f"_plug{i}", *tri(m)) for i, m in enumerate(plugs)], chains, metas, h=k.pop("h", H), **k)
def pipe(tilt=20.0, **k):
    """Two flanged halves of a bent pipe, bore 10, wall 2, tilted so nothing is aligned with the test lines."""
    P = cad.fillet([(0, 0, 0), (60, 0, 0), (60, 50, 0), (60, 50, 60)], 18); a = cad.sweep(P, 7, 5, 24); e = cad.put(cad.tube(12, 5, -4, 0, 24), cad.aim(P[0], P[0] - P[1])); return cad.U(a, cad.move(cad.tube(12, 5, 0, 4, 24)))
def tilt(m, a=17.0): return m.rotate((a, a * .7, a * 1.3))
def tp(p, a=17.0): return np.array(Manifold.cube((.001,) * 3, True).translate(tuple(map(float, p))).rotate((a, a * .7, a * 1.3)).bounding_box()).reshape(2, 3).mean(0)
CASES = []
def case(name, expect, got, detail): CASES.append(dict(case=name, expected=expect, got=got, caught_or_clean=bool(got == expect), detail=detail)); print(f"{'ok  ' if got == expect else 'BAD '} {name}: expected {expect}, got {got}   {detail}")
def kinds(r): return sorted({p["kind"] for p in r["problems"]}) or ["clean"]
if __name__ == "__main__":
    t0 = time.time(); caps = [tilt(cad.cyl(6, -2, .01, 24)), tilt(cad.put(cad.cyl(6, 0, 2, 24), cad.shift(60, 50, 60) @ cad.aim((0, 0, 0), (0, 0, 1))))]; A, B = tp((4, 0, 0)), tp((60, 50, 56)); CH = [("helium", "pipe", [("in", A), ("out", B)])]; pp = tilt(pipe())
    r = go({"pipe": pp}, CH, caps); case("good bent pipe", ["clean"], kinds(r), f"volume {r['chains'][0]['volume_cm3']} cm3, exact {np.pi * 25 * 142 / 1000:.1f} or so")
    h1, h2 = (30, 6, 0), (60, 30, 6); bad = pp - tilt(cad.put(cad.cyl(.8, -3, 3, 12), cad.aim(h1, (0, 1, 0)))) - tilt(cad.put(cad.cyl(1.2, -3, 3, 12), cad.aim(h2, (0, 0, 1)))); r = go({"pipe": bad}, CH, caps)
    P = [np.array(p["hole"]["at"]) for p in r["problems"] if "hole" in p]; e = [min([np.linalg.norm(q - tp(h)) for q in P], default=99) for h in (h1, h2)]; case("pipe with two drilled holes, 1.6 and 2.4 mm", ["leak to outside"], kinds(r), f"{len(P)} holes reported, {e[0]:.1f} and {e[1]:.1f} mm from where they were drilled"); case("  both holes located within 3 mm", True, max(e) < 3, "")
    blk = (60, 25, 0); r = go({"pipe": pp, "plug_left_in": tilt(cad.put(cad.cyl(5.2, -1, 1, 24), cad.aim(blk, (0, 1, 0))))}, CH, caps); b = [p["blocked"] for p in r["problems"] if "blocked" in p]; case("pipe with a blocked passage", ["not reached"], kinds(r), f"reported {np.linalg.norm(np.array(b[0]['at']) - tp(blk)):.1f} mm from the blockage; nearest {b[0]['nearest_parts'][:2]}" if b else "")
    body = cad.box((0, -15, -10), (60, 15, 10)); two = body - cad.put(cad.cyl(4, 3, 57, 24), cad.shift(0, 6)) - cad.put(cad.cyl(4, 3, 57, 24), cad.shift(0, -6)); C2 = [("hydrogen", "bore A", [("a1", tp((8, 6, 0))), ("a2", tp((52, 6, 0)))]), ("oxygen", "bore B", [("b1", tp((8, -6, 0))), ("b2", tp((52, -6, 0)))])]
    r = go({"block": tilt(two)}, C2); case("two bores with a 4 mm wall between", ["clean"], kinds(r), "")
    x = cad.put(cad.cyl(1.0, -6, 6, 12), cad.aim((33, 0, 0), (0, 1, 0))); r = go({"block": tilt(two - x)}, C2); q = [p["hole"] for p in r["problems"] if "hole" in p]; case("the same with a 2 mm cross hole", ["fluids joined"], kinds(r), f"reported {np.linalg.norm(np.array(q[0]['at']) - tp((33, 0, 0))):.1f} mm from the cross hole" if q else "")
    s = cad.tube(12, 6, 0, 40, 48); sh = cad.rod(5.7, -10, 50); r = go({"sleeve": tilt(s), "shaft": tilt(sh)}, [("helium", "gap", [("mid", tp((20, 8.5, 0)))])]); case("probe put inside metal", ["probe in metal"], kinds(r), r["problems"][0]["nearest_parts"][0] if r["problems"] else "")
    v = cad.rev([(0, 0), (50, 0), (50, 12), (0, 12)], 48) - cad.cyl(10, 4, 46, 48) - cad.cyl(6, 40, 60, 48); r = go({"housing": tilt(v), "shaft": tilt(cad.rod(5.8, 20, 70))}, [("helium", "housing", [("inside", tp((10, 0, 0)))])]); case("0.2 mm running gap round a shaft (by design not seen)", ["clean"], kinds(r), "seals and running gaps are outside what this test can see")
    r = go({"tube": tilt(cad.tube(1.05, .75, 0, 30, 24)), "end_a": tilt(cad.cyl(2, -2, 0, 24)), "end_b": tilt(cad.cyl(2, 30, 32, 24))}, [("helium", "tube", [("a", tp((3, 0, 0))), ("b", tp((27, 0, 0)))])], h=.2); case("cooler tube: bore 1.5, wall 0.3, step 0.2", ["clean"], kinds(r), f"volume {r['chains'][0].get('volume_cm3')} cm3")
    r = go({"tube": tilt(cad.tube(1.05, .75, 0, 30, 24)) - tilt(cad.put(cad.cyl(.45, 0, 3, 12), cad.aim((14, 0, 0), (0, 1, 0)))) , "end_a": tilt(cad.cyl(2, -2, 0, 24)), "end_b": tilt(cad.cyl(2, 30, 32, 24))}, [("helium", "tube", [("a", tp((3, 0, 0))), ("b", tp((27, 0, 0)))])], h=.2); case("the same tube with a 0.9 mm hole", ["leak to outside"], kinds(r), str([p["hole"]["at"] for p in r["problems"] if "hole" in p][:1]))
    # ---- contact checker (tools/check.py) on a throw-away cache
    import check, solids; D = {}
    def item(i, m): v, f = tri(m); solids._P["t", i] = dict(v=v, f=f); return dict(id=i, module="t", proto=i, M=np.eye(4).tolist(), bbox=list(m.bounding_box()), tris=len(f))
    a, b, c, d = item("a", cad.box((0, 0, 0), (10, 10, 10))), item("b", cad.box((10, 0, 0), (20, 10, 10))), item("c", cad.box((19, 0, 0), (30, 10, 10))), item("d", cad.box((40, 0, 0), (50, 10, 10)))
    r = check.contacts([a, b]); case("two boxes face to face", (0, 1), (len(r["overlaps"]), len(r["touching"])), "(overlaps, contacts)")
    r = check.contacts([a, b, c, d]); case("two boxes overlapping by 100 mm3", [("b", "c", 100.0)], r["overlaps"], ""); comps, _ = check.loose([a, b, c, d], r["touching"]); case("a floating part", [["a", "b", "c"], ["d"]], [sorted(x) for x in comps], "")
    e = item("e", cad.box((10.12, 0, 0), (20, 10, 10))); r = check.contacts([a, e]); case("a contact missed by 0.12 mm", (0, .12), (len(r["touching"]), round(r["gap"][("a", "e")], 3)), "(contacts, gap)")
    # ---- walls and shaft clearance (tools/flood.py)
    if True:
        w = flood.walls([("w", *tri(tilt(cad.rev([(0, 8), (40, 8), (40, 10), (0, 9)], 96))))], n=4000)[0]; case("wall tapering from 2 to 1 mm", True, .9 < w["thinnest_mm"] < 1.15, f"thinnest {w['thinnest_mm']} mm at {w['at']}")
        g = flood.clearance([item("rotor", cad.cyl(9.9, 0, 10, 96))], [item("case", cad.tube(12, 10, 0, 10, 96))]); case("rotor 0.1 mm from its casing", 1, len(g["too_close"]), str(g["too_close"])); g = flood.clearance([item("rotor2", cad.cyl(9.6, 0, 10, 96))], [item("case2", cad.tube(12, 10, 0, 10, 96))]); case("rotor 0.4 mm from its casing", 0, len(g["too_close"]), f"smallest {g['smallest_mm']} mm")
    ok = all(c["caught_or_clean"] for c in CASES); print(f"{sum(c['caught_or_clean'] for c in CASES)} of {len(CASES)} as expected, {time.time() - t0:.0f} s"); json.dump(dict(passed=ok, cases=CASES), open(f"{R}/checks/test_checks.json", "w"), indent=1, default=str); sys.exit(not ok)
