"""THE CONTRACT. Only the lead edits this file. mm, degrees; engine axis +X; angle t about X (t=90 is up). See common.py.
AIR:      spike+cowl -> annular diffuser -> plenum outside the cooler drum -> INWARD through the tubes -> compressor -> 6 air pipes -> air ring -> 12 chambers.
          Spare air stays outside the drum -> 6 bypass ducts -> bypass burners.
HELIUM (closed loop): circulator -> cooler inner headers -> tubes -> outer headers (hot) -> heater -> turbine -> exchanger B -> exchanger A -> circulator.
HYDROGEN: tank -> pump -> exchanger A -> exchanger B -> (pump turbine, oxygen pump turbine -> heater burner -> hydrogen-rich gas -> fuel ring -> 12 injectors)
          and (-> cooling ring -> chamber wall channels -> injectors) and (-> plug wall channels -> plug base).
OXYGEN:   tank -> pump -> oxygen ring -> 12 injectors;  small branch -> heater burner.
"""
import numpy as np
from cad import pol, er, et, aim, rx, shift, D2R

# ---- inlet (module intake)
CONE_HALF = 15.0; SHOCK_DEG = 20.03         # Taylor-Maccoll at Mach 5 (src/calcs.py): the shock meets the lip
X_LIP, R_LIP = 1097.0, 400.0
# plane A: intake | cooler casing
XA = 1700.0; RA_OUT = 540.0; RA_OUT_OD = 544.0; RA_FL = 575.0; RA_BC = 560.0; NA = 48; DA = 10     # outer wall: bore, OD, flange OD, bolt circle, bolts M10
RA_IN = 425.0; RA_IN_ID = 421.0; RA_IN_FL = 390.0; RA_IN_BC = 405.0; NA_IN = 36; DA_IN = 8         # hub wall: OD, ID, inward flange inner radius, bolt circle
# ---- cooler (module cooler)
X_DRUM0, X_DRUM1 = 1720.0, 2420.0; R_DRUM_IN, R_DRUM_OUT = 250.0, 432.0
# plane B: aft face of the cooler's rear bulkhead; everything behind bolts to it
XB = 2500.0; RB_RIM = 575.0
# ---- compressor and turbine (module core)
R_CORE_IN = 200.0; BC_CORE_IN = 228.0; N_CORE_IN = 24; D_CORE_IN = 8; X_CORE1 = 3090.0
R_CORE_MAX = 232.0                         # nothing of the core outside this radius (<=170 behind x=2920)
# ---- pods between the bypass ducts
R_POD = 400.0; POD_R = 105.0; X_POD0, X_POD1 = 2540.0, 3080.0     # pod axis radius, largest pod body radius, axial limits
PODS = {"H2 pump": 30, "Helium heater": 90, "Oxygen pump": 150, "Helium circulator": 210, "Exchanger A": 270, "Exchanger B": 330}
POD_PADS = [(R, 13 * s) for R in (365.0, 440.0) for s in (-1, 1)]  # each pod's front bracket bolts to plane B here: (radius, angle from pod centre), M10, tapped holes made by cooler
# ---- bypass (module bypass): at t=0,60,...; straight at R=478 until x~2800, then sweeping out to R=540 by x=3100, burner to x~3560, nozzle exit x<=3760
T_BYP = [0, 60, 120, 180, 240, 300]; R_BYP0, R_BYP1 = 478.0, 540.0; D_BYP = 130.0; BYP_FL = 88.0; BYP_BC = 79.0; N_BYP = 12; D_BYP_BOLT = 8; R_BYP_BURN = 92.0
def byp_center(x):
    s = np.clip((x - 2800) / 300, 0, 1); return R_BYP0 + (R_BYP1 - R_BYP0) * s * s * (3 - 2 * s)
# ---- chambers (module chambers). Local frame of chamber k: +X along the jet, origin at the injector face centre.
N_CH = 12; T_CH = [15 + 30 * k for k in range(12)]; CANT = 10.0; XF = 3290.0; RF = 365.0
CH_RI = 42.0; CH_RT = 24.0; CH_RE = 48.0; L_THROAT = 180.0; L_EXIT = 290.0; CH_ROUT = 62.0   # bore, throat, exit radii; throat/exit at local x; largest outside radius forward of local x=250
def chamber_frame(k): return rx(T_CH[k]) @ shift(XF, RF, 0) @ rz(-CANT)
def rz(a): c, s = np.cos(a * D2R), np.sin(a * D2R); M = np.eye(4); M[:2, :2] = [[c, -s], [s, c]]; return M
# rings feeding the chambers (centre circle radius, x, outside pipe radius, wall): all made by module chambers with their branches
RING = {"lox": (365.0, 3130.0, 26.0, 2.5), "air": (250.0, 3190.0, 32.0, 2.5), "fuelgas": (425.0, 3168.0, 34.0, 2.5), "coolant": (400.0, 3545.0, 16.0, 2.0)}
# ---- thrust ring (module thrust): plate with 12 chamber seats; chamber flanges bolt to its AFT face
X_TR0, X_TR1 = 3240.0, 3262.0; R_TR_IN, R_TR_OUT = 292.0, 440.0; R_SEAT = 66.0      # seat hole radius, square to the chamber axis; see chamber_frame
SEAT_LOCAL_X = -26.0; CH_FL = 80.0; CH_BC = 73.0; N_CHB = 12; D_CHB = 6               # chamber mounting flange (front face at local x=-26) and M6 bolts; the plate carries a 10 deg canted boss there
T_STRUT = [60 * k + s * 17 for k in range(6) for s in (-1, 1)]; R_STRUT = 18.0; STRUT0 = (2500.0, 540.0); STRUT1 = (3240.0, 478.0)     # 12 thrust struts, end pads on plane B (4 x M8 on 44 mm circle) and on lugs of the thrust ring
def strut_point(t, x): s = (x - STRUT0[0]) / (STRUT1[0] - STRUT0[0]); return pol(x, STRUT0[1] + s * (STRUT1[1] - STRUT0[1]), t)
# ---- plug (module thrust)
X_PLUG0, R_PLUG0, X_PLUG1, R_PLUG1 = 3560.0, 255.0, 4150.0, 88.0          # plug contour start and truncated base; forward shell runs from the thrust ring inner edge to X_PLUG0
R_MAX = 650.0                               # nothing sticks out further than this (tank flanges may)

# ---- PORTS: planar joint between two owners. pos = centre of the joint face, dir = out of the owner that MAKES the port (towards the pipe that arrives),
#      ri = bore radius, ro = pipe outside radius. Port owner makes a flange (or weld stub if fl=None): fl=(flange OD radius, bolt circle radius, number of bolts, bolt dia); the pipe owner makes the mating flange AND the bolts.
P = {}
def _p(name, owner, user, pos, d, ri, ro, fl, fluid): P[name] = dict(owner=owner, user=user, pos=np.array(pos, float), dir=np.array(d, float), ri=ri, ro=ro, fl=fl, fluid=fluid)
F = lambda ro, n, d: (ro + 1.1 * d + 1.6 * d, ro + 1.25 * d, n, d)     # flange size from pipe OD
XP, XM = (1, 0, 0), (-1, 0, 0)
for i, t in enumerate(T_BYP):
    _p(f"BYP_{i}", "cooler", "bypass", pol(XB, R_BYP0, t), XP, 65, 68, (BYP_FL, BYP_BC, N_BYP, D_BYP_BOLT), "air")
    _p(f"AIR_OUT_{i}", "core", "lines", pol(2910, 205, t), XP, 25, 27, None, "air"); _p(f"AIR_IN_{i}", "chambers", "lines", pol(3150, 250, t), XM, 25, 27, None, "air")
_p("CORE_AIR_IN", "cooler", "core", (XB, 0, 0), XP, 200, 204, (242, BC_CORE_IN, N_CORE_IN, 8), "air")
_p("HE_HOT_OUT", "cooler", "lines", pol(XB, 470, 90), XP, 35, 38, F(38, 8, 8), "helium"); _p("HE_COLD_IN", "cooler", "lines", pol(XB, 330, 210), XP, 32, 35, F(35, 8, 8), "helium")
_p("HTR_HE_IN", "heat", "lines", pol(2560, 470, 90), XM, 35, 38, F(38, 8, 8), "helium")
_p("HTR_HE_OUT", "heat", "lines", pol(2950, 300, 90), -er(90), 35, 38, None, "helium"); _p("TURB_HE_IN", "core", "lines", pol(2950, 215, 90), er(90), 35, 38, None, "helium")
_p("TURB_HE_OUT", "core", "lines", pol(2985, 215, 330), er(330), 35, 38, None, "helium"); _p("HXB_HE_IN", "heat", "lines", pol(2985, 300, 330), -er(330), 35, 38, None, "helium")
def _r(name, owner, x, t, ri, ro, d, fluid, n=6, r=505): _p(name, owner, "lines", pol(x, r, t), er(t), ri, ro, F(ro, n, d), fluid)
_r("HXB_HE_OUT", "heat", 2670, 330, 32, 35, 8, "helium", 8); _r("HXA_HE_IN", "heat", 2670, 270, 32, 35, 8, "helium", 8); _r("HXA_HE_OUT", "heat", 2945, 270, 28, 31, 8, "helium", 8)
_r("CIRC_IN", "pumps", 2985, 210, 28, 31, 8, "helium", 8); _p("CIRC_OUT", "pumps", "lines", pol(2560, 330, 210), XM, 32, 35, F(35, 8, 8), "helium")
_r("H2_PUMP_IN", "pumps", 2600, 30, 38, 41, 8, "hydrogen", 8); _r("H2_PUMP_OUT", "pumps", 2710, 30, 20, 23, 6, "hydrogen"); _r("H2_TURB_IN", "pumps", 2890, 30, 17, 20, 6, "hydrogen"); _r("H2_TURB_OUT", "pumps", 2990, 30, 24, 27, 6, "hydrogen")
_r("LOX_PUMP_IN", "pumps", 2600, 150, 38, 41, 8, "oxygen", 8); _r("LOX_PUMP_OUT", "pumps", 2710, 150, 19, 22, 6, "oxygen"); _r("LOX_TURB_IN", "pumps", 2890, 150, 17, 20, 6, "hydrogen"); _r("LOX_TURB_OUT", "pumps", 2990, 150, 24, 27, 6, "hydrogen")
_r("HXA_H2_IN", "heat", 3050, 270, 18, 21, 6, "hydrogen"); _r("HXA_H2_OUT", "heat", 2570, 270, 20, 23, 6, "hydrogen"); _r("HXB_H2_IN", "heat", 2570, 330, 20, 23, 6, "hydrogen"); _r("HXB_H2_OUT", "heat", 3050, 330, 26, 29, 6, "hydrogen")
_r("HTR_H2_IN", "heat", 2630, 90, 24, 27, 6, "hydrogen"); _r("HTR_LOX_IN", "heat", 2705, 90, 8, 10, 6, "oxygen", 4); _p("HTR_GAS_OUT", "heat", "lines", pol(3080, 425, 90), XP, 32, 35, F(35, 8, 6), "gas")
_p("LOX_RING_IN", "chambers", "lines", pol(3098, 365, 150), XM, 20, 23, None, "oxygen"); _p("FUEL_RING_IN", "chambers", "lines", pol(3130, 425, 90), XM, 32, 35, None, "gas")
_p("COOL_RING_IN", "chambers", "lines", pol(3545, 420, 30), er(30), 18, 20, None, "hydrogen"); _p("PLUG_H2_IN", "thrust", "lines", pol(3270, 150, 330), XM, 11, 13, None, "hydrogen")
_p("H2_TANK", "lines", "outside", pol(2600, 690, 30), er(30), 38, 41, F(41, 8, 8), "hydrogen"); _p("LOX_TANK", "lines", "outside", pol(2600, 690, 150), er(150), 38, 41, F(41, 8, 8), "oxygen")
PORTS = P
def port_frame(name, up=None):
    """4x4 with origin on the joint face and +X pointing OUT of the port owner. The owner builds towards local -X; the pipe owner towards local +X."""
    q = P[name]; return aim(q["pos"], q["dir"], up if up is not None else ((1, 0, 0) if abs(q["dir"][0]) < .5 else (0, 0, 1)))
# Bolt k of a port sits at angle 360*(k+0.5)/n in that frame (cad.flange(..., t0=180/n)); bolt size d, clearance hole d+0.6.

# hydrogen for the bypass burners: module lines makes a thin ring line (bore 6, outside 8) fed from the warm hydrogen manifold; module bypass ends its stubs at BYPFUEL_k
for i, t in enumerate(T_BYP): _p(f"BYPFUEL_{i}", "bypass", "lines", pol(3150, 632, t), XM, 6, 8, None, "hydrogen")
# free zones for cables, small pipes, boxes: outside the pipes, R 585..650 over the cooler casing (x 1720..2480), R<=650 elsewhere. Pipes that cross a bypass duct stay at R>=590 (duct outside radius with blanket 548).
MODULES = ["intake", "cooler", "core", "pumps", "heat", "chambers", "thrust", "bypass", "lines", "small"]
OWNER_GROUPS = dict(intake=["Inlet"], cooler=["Air cooler"], core=["Compressor and turbine"], pumps=["Hydrogen pump", "Oxygen pump", "Helium loop"], heat=["Helium heater", "Helium loop"], chambers=["Rocket chambers"],
                    thrust=["Plug nozzle", "Thrust structure"], bypass=["Bypass burners"], lines=["Main pipes and valves"], small=["Sensors, wiring and control"])
