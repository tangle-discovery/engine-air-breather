"""Arranges the exploded view of the whole engine:  apply(parts) sets p['explode'] (mm, engine axes: only a shift, nothing is turned) and p['column'] (the group it is laid out with).
 - Along the engine axis, one station behind the other: inlet, cooler, compressor and turbine, pipes, struts and thrust ring, rocket chambers, plug.
 - Two rows above and two below: the six pods (inner rows) and the six bypass ducts (outer rows), each taken apart along its own axis.
Inside a station or unit the builder's own offsets are kept, stretched or squeezed along the axis by SPREAD. Gaps are measured from the real sizes, so nothing piles up; what still meets is reported.
  python3 tools/explode.py    prints the layout of what is in out/_cache"""
import sys, os, json, re
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/src", R + "/tools"]
import numpy as np
GAP, ROWGAP = 90.0, 70.0
STATIONS = [("Air inlet", lambda p: p["module"] == "intake"), ("Air cooler", lambda p: p["module"] == "cooler"), ("Compressor and turbine", lambda p: p["module"] == "core"), ("Pipes and valves", lambda p: p["module"] == "lines"),
            ("Struts and thrust ring", lambda p: p["module"] == "thrust" and "plug" not in p["id"]), ("Rocket chambers", lambda p: p["module"] == "chambers"), ("Plug nozzle", lambda p: p["module"] == "thrust")]
SPREAD = {"Air inlet": .5, "Air cooler": .7, "Compressor and turbine": .6, "Pipes and valves": .3, "Struts and thrust ring": .5, "Rocket chambers": 1.9, "Plug nozzle": .7, "Bypass": .8, "Pod": .8}
SIDE = {"Pipes and valves": .6, "Rocket chambers": 1.0}
def _unit(p):
    m, t = p["module"], p["id"].split("_")
    if m in ("pumps", "heat"): return "Pod", "_".join(t[:2])
    if m == "bypass": return "Bypass", "_".join(t[:2])
    return None
def _box(P, E): B = np.array([p["bbox"] for p in P]); return np.r_[(B[:, :3] + E).min(0), (B[:, 3:] + E).max(0)]
def apply(parts):
    for p in parts: p.setdefault("explode_own", list(p["explode"]))
    units, stat, rest = {}, {}, []
    for p in parts:
        u = _unit(p)
        if u: units.setdefault(u, []).append(p); continue
        for name, f in STATIONS:
            if f(p): stat.setdefault(name, []).append(p); break
        else: rest.append(p)
    def own(P, k): return np.array([p["explode_own"] for p in P], float) * [SPREAD.get(k, 1.), SIDE.get(k, 1.), SIDE.get(k, 1.)]
    boxes, lay, x = {}, [], None
    for name, _ in STATIONS:                                                       # the axis row
        if name not in stat: continue
        P = stat[name]; E = own(P, name); b = _box(P, E); d = np.array([0. if x is None else x + GAP - b[0], 0, 0]); lay.append((P, E + d, name)); boxes[name] = _box(P, E + d); x = boxes[name][3]
    X0 = min((b[0] for b in boxes.values()), default=0.); X1 = max((b[3] for b in boxes.values()), default=5000.); top = {1: max((b[5] for b in boxes.values()), default=0.), -1: -min((b[2] for b in boxes.values()), default=0.)}
    label = {"pumps_h2": "Hydrogen pump", "pumps_lox": "Oxygen pump", "pumps_circ": "Helium circulator", "heat_htr": "Helium heater", "heat_hxa": "Heat exchanger A", "heat_hxb": "Heat exchanger B"}
    def angle(P): b = _box(P, np.zeros((len(P), 3))); c = (b[:3] + b[3:]) / 2; return np.degrees(np.arctan2(c[2], c[1])) % 360
    for kind in ("Pod", "Bypass"):
        U = sorted(((angle(P), k[1], P) for k, P in units.items() if k[0] == kind), key=lambda q: q[0])
        for s, row in ((1, [q for q in U if 0 - 1 <= q[0] < 179]), (-1, [q for q in U if q[0] >= 179])):          # each unit leaves on the side where it sits
            if not row: continue
            B = [_box(P, own(P, kind)) for _, _, P in row]; L = [b[3] - b[0] for b in B]; room = X1 - X0; g = max(GAP, (room - sum(L)) / (len(L) + 1)); g = min(g, 700.); x = (X0 + X1) / 2 - (sum(L) + g * (len(L) - 1)) / 2
            a, b_ = x, x + sum(L) + g * (len(L) - 1); z0 = max([(q[5] if s > 0 else -q[2]) for q in boxes.values() if q[3] > a and q[0] < b_] or [0.])          # how far out the neighbours in the row below reach
            for (_, uid, P), b, l in zip(row, B, L):
                d = np.array([x - b[0], -(b[1] + b[4]) / 2, (z0 + ROWGAP - b[2]) if s > 0 else (-z0 - ROWGAP - b[5])]); E = own(P, kind) + d; name = label.get(uid, "Bypass duct " + str(int(uid.split("_")[1]) + 1) if kind == "Bypass" else uid); lay.append((P, E, name)); boxes[name] = _box(P, E); x += l + g
    if rest:                                                                        # sensors, wiring and boxes follow the station they are fixed to
        home = {p["id"]: name for P, _, name in lay for p in P}; cen = {n: np.array([(np.array(p["bbox"][:3]) + p["bbox"][3:]) / 2 for p in P]) for P, _, n in lay}; off = {n: E.mean(0) - 0 for P, E, n in lay}; C = np.array([(np.array(p["bbox"][:3]) + p["bbox"][3:]) / 2 for p in rest]); E = own(rest, "Sensors and wiring")
        zt = -min(b[2] for b in boxes.values()); b = _box(rest, E); d = np.array([(X0 + X1) / 2 - (b[0] + b[3]) / 2, 0, -zt - ROWGAP - b[5]]); lay.append((rest, E + d, "Sensors and wiring")); boxes["Sensors and wiring"] = _box(rest, E + d)
    for P, E, name in lay:
        for p, e in zip(P, E): p["explode"] = [round(float(q), 1) for q in e]; p["column"] = name
    n = list(boxes); meet = [f"{a} / {b}" for i, a in enumerate(n) for b in n[i + 1:] if all(boxes[a][k] < boxes[b][k + 3] and boxes[b][k] < boxes[a][k + 3] for k in (0, 2))]
    return dict(boxes={m: [round(float(q)) for q in b] for m, b in boxes.items()}, boxes_still_meeting=meet, passed=not meet)
if __name__ == "__main__":
    import solids; P = solids.metas(); r = apply(P); [print(f"{k:26s}", v) for k, v in r["boxes"].items()]; print("meeting:", r["boxes_still_meeting"])
