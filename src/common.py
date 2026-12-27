"""Shared contract. Units: millimetres. Engine axis = +X: spike tip at x=0, exhaust towards +X. Angle t (degrees) about X: y=r*cos(t), z=r*sin(t); t=90 is up.
Every subsystem file src/<module>.py exposes  build() -> list[Part].  Never invent numbers or events."""
import json, os, socket, datetime
from dataclasses import dataclass, field
import numpy as np
ROOT = os.environ.get("ENGINE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def version():
    try: return open(f"{ROOT}/run/VERSION").read().strip()
    except Exception: return "v0"

def log_event(agent, part, action, result, ver=None, **extra):
    """One JSON line per REAL event (failures too) in run/events.jsonl."""
    rec = dict(t=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sandbox='local', agent=agent, part=part, version=ver or version(), action=action, result=result)
    rec.update(extra); os.makedirs(f"{ROOT}/run", exist_ok=True)
    with open(f"{ROOT}/run/events.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")

def log_decision(agent, question, options, choice, reason, evidence, parts, changed_later="", when=None):
    """One line per REAL design decision in run/decisions_raw.jsonl. options = [{"option":..,"why_not":..}] for the ones not taken. evidence = file, picture, check result or source. changed_later = what later changed your mind (or "")."""
    rec = dict(t=when or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), agent=agent, question=question, options=options, choice=choice, reason=reason, evidence=evidence, parts=parts, changed_later=changed_later, version=version())
    with open(f"{ROOT}/run/decisions_raw.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")

# material name -> density kg/m3, display colour (sRGB 0-1), metallic, roughness, Blender look (tools/shot.py)
MATERIALS = {
 "Nickel alloy (Inconel 718)":      (8190, (0.62, 0.58, 0.53), 1.0, 0.34, "nickel"),
 "Nickel alloy (Inconel 625)":      (8440, (0.66, 0.64, 0.61), 1.0, 0.28, "tube"),
 "Copper alloy (GRCop-42)":         (8790, (0.80, 0.43, 0.27), 1.0, 0.28, "copper"),
 "Titanium 6Al-4V":                 (4430, (0.50, 0.50, 0.52), 1.0, 0.42, "titanium"),
 "Aluminium-lithium 2195":          (2700, (0.80, 0.81, 0.82), 1.0, 0.36, "aluminium"),
 "Aluminium 6061 (anodised)":       (2700, (0.10, 0.11, 0.13), 0.7, 0.42, "anodised"),
 "Stainless steel 321":             (7900, (0.74, 0.74, 0.74), 1.0, 0.20, "stainless"),
 "Steel A286 (fasteners)":          (7920, (0.55, 0.52, 0.47), 1.0, 0.30, "fastener"),
 "Bearing steel 440C":              (7650, (0.86, 0.87, 0.90), 1.0, 0.08, "mirror"),
 "Silicon nitride":                 (3200, (0.07, 0.07, 0.08), 0.0, 0.12, "nitride"),
 "Niobium alloy C-103":             (8850, (0.30, 0.28, 0.30), 0.9, 0.48, "niobium"),
 "Ceramic composite (C/SiC)":       (2100, (0.055, 0.055, 0.06), 0.1, 0.55, "cmc"),
 "Carbon fibre composite":          (1600, (0.04, 0.04, 0.045), 0.0, 0.30, "carbon"),
 "Zirconia thermal coating":        (5600, (0.86, 0.84, 0.78), 0.0, 0.70, "zirconia"),
 "Gold-coated foil blanket":        (1500, (0.95, 0.68, 0.25), 1.0, 0.25, "goldfoil"),
 "Silver-faced foil blanket":       (1500, (0.85, 0.86, 0.88), 1.0, 0.22, "silverfoil"),
 "Glass-fibre sleeve":              (1900, (0.78, 0.74, 0.62), 0.0, 0.80, "glassfibre"),
 "PTFE":                            (2200, (0.92, 0.92, 0.90), 0.0, 0.45, "ptfe"),
 "Polyimide (orange)":              (1420, (0.75, 0.30, 0.06), 0.0, 0.40, "polyimide"),
 "Cable (silicone jacket)":         (2600, (0.03, 0.03, 0.035), 0.0, 0.50, "cable"),
 "Bronze":                          (8800, (0.71, 0.50, 0.26), 1.0, 0.30, "bronze"),
 "Graphite":                        (1800, (0.10, 0.10, 0.11), 0.2, 0.45, "graphite"),
}
GROUPS = ["Inlet", "Air cooler", "Compressor and turbine", "Hydrogen pump", "Oxygen pump", "Helium heater", "Helium loop", "Rocket chambers", "Plug nozzle", "Thrust structure",
          "Bypass burners", "Main pipes and valves", "Sensors, wiring and control"]

@dataclass
class Part:
    id: str                      # unique snake_case, prefixed by module, e.g. "cool_module_1_04"
    name: str                    # plain name for visitors
    group: str                   # one of GROUPS
    function: str                # ONE true sentence in plain words: what it does
    material: str                # a key of MATERIALS
    proto: object                # cad.Proto (share ONE Proto between identical parts) or a bare Manifold
    M: object = None             # 4x4 placement of the proto (None = already in engine coordinates)
    explode: tuple = (0, 0, 0)   # mm, exploded view offset in engine axes (axial spread + outward)
    touches: list = field(default_factory=list)   # ids it must really touch (checked)
    cover: bool = False          # True = removable panel, taken off in the hero picture
    notes: str = ""
