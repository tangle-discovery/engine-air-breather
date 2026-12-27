"""Textbook estimates for the display concept. Everything here is CALCULATED, NOT TESTED.  python3 src/calcs.py  -> checks/calcs.json and CALCS.md
run() -> dict(metrics, inputs, assumed, sources, limitations, findings, states, speeds). SI units unless a name says otherwise.
Geometry is read from layout.py and from the constants of the module files (cooler, core, heat, pumps, chambers); nothing is copied by hand. Values chosen by us are in ASSUMED.
Needs Cantera (equilibrium gas) and CoolProp (fluid tables), installed in tools/pylib; without them run() returns the last saved checks/calcs.json."""
import os, sys, json, importlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path += [ROOT + "/tools/pylib", os.path.join(ROOT, "..", "..", "tools", "pylib")]
import numpy as np
from math import pi, sqrt, sin, cos, tan, log, exp, radians, degrees, atan, asin
import layout as L
try: import cantera as ct; from CoolProp.CoolProp import PropsSI as CP; HAVE = True
except Exception: HAVE = False
STATUS = "calculated, not tested"; G0 = 9.80665; RA = 287.05; RU = 8314.46
SRC = {
 "atm": "U.S. Standard Atmosphere 1976, 20-32 km layer: 216.65 K at 20 km rising 1 K/km of geopotential height (layer values confirmed in search extracts of ITU-R P.835 and Wikipedia 'Barometric formula'); pressure from the hydrostatic equation.",
 "tm": "Taylor & Maccoll 1933, conical shock flow; solution procedure (guess the shock angle, integrate to the cone) as described on NASA Glenn's 'Supersonic Cone Flow' page (search extract; page could not be opened).",
 "isen": "Compressible mass flow function, NASA Glenn 'Mass Flow Choking' page: mdot = A pt/sqrt(Tt) sqrt(g/R) M [1+(g-1)/2 M^2]^-((g+1)/(2(g-1))) (formula seen in search extract).",
 "rec": "MIL-E-5008B inlet recovery 1-0.075(M-1)^1.35, NASA Glenn inlet page (formula seen in search extract). Used only as an upper bound.",
 "zuk": "Zukauskas 1972 tube-bank correlation, coefficients as in Incropera, Table 7.5/7.6 (numbering depends on edition): staggered, Re 1e3-2e5: C=0.35(ST/SL)^0.2, m=0.60, Pr^0.36. Below Re 1000: single cylinder, C=0.51, m=0.50 (C and m seen in search extracts except the last pair, which is from memory).",
 "eu": "Euler-number fit for a staggered bank with pitch ratio 2 (Zukauskas & Ulinskas, as tabulated on Thermopedia 'Tube Banks, Crossflow over'). COEFFICIENTS FROM MEMORY: the page exists but could not be opened. Treat the pressure drop as +-50 %.",
 "gni": "Gnielinski: Nu=(f/8)(Re-1000)Pr/(1+12.7 sqrt(f/8)(Pr^(2/3)-1)), f=(0.79 ln Re-1.64)^-2, valid 3000<Re<5e6 (seen in search extracts: BYU ME340 table 8.5, Waterloo ME353). Laminar below Re 2300: Nu=3.66 (textbook value).",
 "ntu": "Effectiveness-NTU, counterflow: e=(1-exp(-NTU(1-Cr)))/(1-Cr exp(-NTU(1-Cr))), Kays & London / Incropera (formula seen in search extract). The cooler is multi-pass cross-counterflow, so this is slightly optimistic.",
 "turbo": "Steady-flow energy equation with isentropic efficiency (any thermodynamics text). Pump: dp = psi rho U^2 per stage (head coefficient as in MIT OCW 16.512 lecture 26, search extract).",
 "rocket": "Ideal rocket relations (Sutton & Biblarz ch. 3; equation numbers not checked): mdot = pc At/c*, F = mdot ve + (pe-pa)Ae, Isp = F/(mdot g0). Gas state from chemical equilibrium (Cantera, h2o2.yaml), shifting equilibrium in the nozzle; propellant enthalpies of the liquids from CoolProp.",
 "plug": "Plug nozzle: Angelino, 'Approximate method for plug nozzle design', AIAA J. 2(10) 1964 (method named in several papers found; original not opened): outer lip turns the jet by the difference of Prandtl-Meyer angles.",
 "stress": "Thin-wall hoop stress p r/t (standard; no page opened) and Euler column load pi^2 E I/L^2, pinned ends (confirmed in search extracts: Purdue CE270 ch. 8).",
 "mat": "Inconel 718 yield 896 MPa at 650 C: Brinkman & Korth data, University of Waterloo fatigue page (search extract). Other strengths are handbook-type values from memory, not checked.",
}
A_ = lambda key, value, unit, why: ASSUMED.__setitem__(key, dict(value=value, unit=unit, source="design choice: " + why)) or value
ASSUMED = {}
A_("mach", 5.0, "-", "switch-over speed named in the concept"); A_("altitude_km", 26.0, "km", "dynamic pressure near 38 kPa"); A_("recovery", 0.30, "-", "total pressure kept by the intake; must lie between the single-normal-shock and the MIL-spec bounds computed here")
A_("core_fraction", 0.5, "-", "share of the captured air that goes through the cooler and compressor; the rest goes to the six bypass burners"); A_("t_he_cold", 330.0, "K", "helium entering the cooler"); A_("t_he_turbine", 950.0, "K", "helium entering the turbine, limited by nickel alloy pipes")
A_("mdot_he", 6.0, "kg/s", "helium circulating"); A_("p_he", 10.0e6, "Pa", "helium pressure after the circulator"); A_("he_loop_loss", 0.12, "-", "pressure lost round the loop without the turbine"); A_("eta_c", 0.85, "-", "compressor efficiency"); A_("eta_t", 0.87, "-", "helium turbine efficiency")
A_("eta_circ", 0.80, "-", "circulator efficiency"); A_("eta_pump", 0.70, "-", "pump efficiency"); A_("eta_tp", 0.60, "-", "pump-turbine efficiency"); A_("psi", 0.55, "-", "pump head coefficient per stage"); A_("u_tip", 380.0, "m/s", "blade tip speed of compressor stage 1"); A_("air_line_loss", 0.10, "-", "pressure lost between compressor and chambers")
A_("dt_hx", 60.0, "K", "smallest temperature difference at the warm end of the exchangers"); A_("pc", 4.0e6, "Pa", "rocket chamber pressure"); A_("of", 6.0, "-", "rocket oxygen/hydrogen mass ratio"); A_("h2_heater_fraction", 0.5, "-", "share of the rocket hydrogen that passes the pump turbines and the heater"); A_("p_h2_pump", 10.0e6, "Pa", "hydrogen pump outlet, 2.5 x chamber pressure")
A_("plug_share", 0.15, "-", "share of the cooling hydrogen sent to the plug wall"); A_("p_lox_pump", 7.0e6, "Pa", "oxygen pump outlet, 1.75 x chamber pressure"); A_("p_h2_turb_out", 5.8e6, "Pa", "hydrogen after the pump turbines, enough to enter the heater"); A_("p_gas", 4.9e6, "Pa", "hot gas after the heater, 20 % above the chamber"); A_("t_gas", 900.0, "K", "hot gas leaving the heater"); A_("p_tank", 0.3e6, "Pa", "tank pressure"); A_("t_h2_air_max", 850.0, "K", "highest hydrogen temperature allowed")
V = lambda k: ASSUMED[k]["value"]

def geo(mod):
    try: return importlib.import_module(mod)
    except Exception: return None
def area(r_mm, n=1): return n * pi * (r_mm * 1e-3) ** 2
def bis(f, a, b, n=80):
    fa = f(a)
    for _ in range(n):
        c = .5 * (a + b); fc = f(c)
        if fa * fc <= 0: b = c
        else: a, fa = c, fc
    return .5 * (a + b)
def wheel(tag):
    """Outer radius (mm) of the built pump wheel, measured on the published part."""
    try: it = [q for q in json.load(open(f"{ROOT}/out/_cache/pumps/meta.json"))["items"] if q["id"].startswith(f"pumps_{tag}_impeller")][0]; v = np.load(f"{ROOT}/out/_cache/pumps/{it['proto']}.npz")["v"]; return float(np.hypot(v[:, 1], v[:, 2]).max())
    except Exception: return None
# ------------------------------------------------------------------ formulas
def atmosphere(z_km):
    H = 6356.766 * z_km / (6356.766 + z_km); g = G0; p11 = 101325 * (216.65 / 288.15) ** (g / (RA * .0065)); p20 = p11 * exp(-g * 9000 / (RA * 216.65)); T = 216.65 + (H - 20); p = p20 * (T / 216.65) ** (-g / (RA * .001)); return T, p, p / (RA * T)
def cone(M, beta, g=1.4):
    """March the Taylor-Maccoll equation inwards from a shock at angle beta; returns cone half angle, surface Mach number and shock total-pressure ratio."""
    Mn = M * sin(beta); d = atan(2 / tan(beta) * (Mn ** 2 - 1) / (M ** 2 * (g + cos(2 * beta)) + 2)); Mn2 = sqrt((1 + (g - 1) / 2 * Mn ** 2) / (g * Mn ** 2 - (g - 1) / 2)); M2 = Mn2 / sin(beta - d); v = 1 / sqrt(2 / ((g - 1) * M2 ** 2) + 1); y = np.array([v * cos(beta - d), -v * sin(beta - d)]); t = beta; h = -2e-5
    def f(t, y): r, q = y; a = (g - 1) / 2 * (1 - r * r - q * q); return np.array([q, (q * q * r - a * (2 * r + q / tan(t))) / (a - q * q)])
    h = -beta / 4000
    while y[1] < 0 and t > 1e-3: k1 = f(t, y); k2 = f(t + h / 2, y + h / 2 * k1); k3 = f(t + h / 2, y + h / 2 * k2); k4 = f(t + h, y + h * k3); y0, y = y, y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += h
    t -= h * y[1] / (y[1] - y0[1]); v2 = y[0] ** 2; return t, sqrt(2 / (g - 1) * v2 / (1 - v2)), shock_p0(Mn, g)
def shock_p0(Mn, g=1.4): return ((g + 1) * Mn ** 2 / ((g - 1) * Mn ** 2 + 2)) ** (g / (g - 1)) * ((g + 1) / (2 * g * Mn ** 2 - (g - 1))) ** (1 / (g - 1))
def flowfun(M, g, R): return sqrt(g / R) * M * (1 + (g - 1) / 2 * M * M) ** (-(g + 1) / (2 * (g - 1)))      # mdot sqrt(Tt)/(A pt)
def duct_mach(m, A, p0, T0, g, R):
    x = m * sqrt(T0) / (A * p0); return bis(lambda M: flowfun(M, g, R) - x, 1e-4, 1) if x < flowfun(1, g, R) else None
def nu_pipe(Re, Pr):
    if Re < 2300: return 3.66
    f = (.79 * log(max(Re, 3000)) - 1.64) ** -2; N = lambda R: f / 8 * (R - 1000) * Pr / (1 + 12.7 * sqrt(f / 8) * (Pr ** (2 / 3) - 1)); return N(Re) if Re >= 3000 else 3.66 + (N(3000) - 3.66) * (Re - 2300) / 700
def eps_cf(ntu, cr): return ntu / (1 + ntu) if abs(1 - cr) < 1e-6 else (1 - exp(-ntu * (1 - cr))) / (1 - cr * exp(-ntu * (1 - cr)))
def pm(M, g): return sqrt((g + 1) / (g - 1)) * atan(sqrt((g - 1) / (g + 1) * (M * M - 1))) - atan(sqrt(M * M - 1))
def h2(what, T, p): return CP(what, "T", T, "P", p, "ParaHydrogen" if T < 60 else "Hydrogen")
def h2_h(T, p):                                # enthalpy on one scale (equilibrium hydrogen, zero at 298.15 K, 1 bar)
    return CP("H", "T", T, "P", p, "Hydrogen") - CP("H", "T", 298.15, "P", 1e5, "Hydrogen")
def gas():
    return ct.Solution("h2o2.yaml")
def equil(g, comp, p, h):                      # comp mass fractions, enthalpy per kg on the 298.15 K formation scale
    def at(t): g.TPY = t, p, comp; g.equilibrate("TP"); return g.h - h                 # solved for temperature, because liquid propellants start below any gas enthalpy
    at(bis(at, 700, 4200, 45)); return g
def expand(g):
    """Shifting-equilibrium expansion of the state in g: c*, and a function area ratio -> (ve, pe, M, T)."""
    h0, s0, p0, T0 = g.h, g.s, g.P, g.T; gs = g.cp / g.cv; mw = g.mean_molecular_weight
    def at(p): g.SP = s0, p; g.equilibrate("SP"); u = sqrt(max(0, 2 * (h0 - g.h))); return g.density * u, u, g.T, g.cp / g.cv, g.mean_molecular_weight
    pp = np.linspace(.50, .64, 57) * p0; G = [at(p)[0] for p in pp]; i = int(np.argmax(G)); k = np.polyfit(pp[max(0, i - 3):i + 4] / p0, G[max(0, i - 3):i + 4], 2); Gm = np.polyval(k, -k[1] / (2 * k[0]))
    def noz(eps):
        lo, hi = 1e-5, .5
        for _ in range(60):
            m = sqrt(lo * hi)
            if Gm / at(m * p0)[0] > eps: lo = m
            else: hi = m
        G_, u, T, gam, w = at(m * p0); return dict(ve=u, pe=m * p0, T=T, M=u / sqrt(gam * RU / w * T), gam=gam)
    return dict(cstar=p0 / Gm, T0=T0, gam=gs, mw=mw, noz=noz, p0=p0)

def run():
    f = f"{ROOT}/checks/calcs.json"
    if not HAVE:
        if os.path.exists(f): print("cantera or CoolProp is missing: nothing was calculated, these are the numbers saved in checks/calcs.json", file=sys.stderr); return json.load(open(f))
        raise RuntimeError("needs cantera and CoolProp: pip install -r python-packages.txt")
    m, find, S, speeds = {}, [], {}, {}
    def M(k, v, unit, src, note=""): m[k] = dict(value=(round(float(v), 6) if v is not None else None), unit=unit, source=src, status=STATUS, **(dict(note=note) if note else {})); return v
    def F(level, text): find.append(dict(level=level, text=text))
    def st(name, p, T, mdot, fluid): S[name] = dict(p_Pa=round(float(p)), T_K=round(float(T), 1), mdot_kg_s=round(float(mdot), 4), fluid=fluid)
    # ================================================================ intake
    Ma = V("mach"); T, p, rho = atmosphere(V("altitude_km")); a = sqrt(1.4 * RA * T); u = Ma * a; q = .5 * rho * u * u; M("ambient_temperature", T, "K", "atm"); M("ambient_pressure", p, "Pa", "atm"); M("flight_speed", u, "m/s", "atm"); M("dynamic_pressure", q, "Pa", "atm")
    b = bis(lambda b: cone(Ma, b)[0] - radians(L.CONE_HALF), radians(12.2), radians(40)); _, Mc, prc = cone(Ma, b); M("cone_shock_angle", degrees(b), "deg", "tm"); M("cone_surface_mach", Mc, "-", "tm"); r_sh = L.X_LIP * tan(b); M("shock_radius_at_lip", r_sh, "mm", "tm"); M("lip_radius", L.R_LIP, "mm", "layout")
    mair = rho * u * area(L.R_LIP); M("air_captured", mair, "kg/s", "isen", "free-stream tube of the lip radius; full capture because the cone shock meets the lip" if abs(r_sh - L.R_LIP) < 1.5 else "shock does not meet the lip: check")
    if abs(r_sh - L.R_LIP) > 1.5: F("problem", f"cone shock passes the lip at r={r_sh:.1f} mm, lip is at {L.R_LIP} mm")
    hs = CP("H", "T", T, "P", p, "Air") + u * u / 2; T0 = bis(lambda t: CP("H", "T", t, "P", 1e5, "Air") - hs, 300, 1990); s0 = CP("S", "T", T, "P", p, "Air"); p0i = exp(bis(lambda l: CP("S", "T", T0, "P", exp(l), "Air") - s0, log(1e4), log(2e7))); M("stagnation_temperature", T0, "K", "isen", "real-gas air (heat capacity rises with temperature); the constant-heat formula gives " + f"{T * (1 + .2 * Ma ** 2):.0f} K"); M("ideal_total_pressure", p0i, "Pa", "isen")
    lo = prc * shock_p0(Mc); hi = 1 - .075 * (Ma - 1) ** 1.35; M("recovery_lower_bound", lo, "-", "tm", "cone shock then one normal shock at cone-surface Mach number"); M("recovery_upper_bound", hi, "-", "rec"); p0 = V("recovery") * p0i; M("plenum_pressure", p0, "Pa", "isen", "assumed recovery 0.30")
    A_A = area(L.RA_OUT) - area(L.RA_IN); M("mach_plane_A", duct_mach(mair, A_A, p0, T0, 1.33, RA), "-", "isen")
    mc = mair * V("core_fraction"); mb = mair - mc; M("core_air", mc, "kg/s", "-"); M("bypass_air", mb, "kg/s", "-"); q_ = L.P["BYP_0"]; Mb = duct_mach(mb, area(q_["ri"], 6), p0, T0, 1.33, RA); M("bypass_mach_plane_B", Mb, "-", "isen", "six ducts at the cooler's rear wall"); Mall = duct_mach(mair, area(q_["ri"], 6), p0, T0, 1.33, RA); M("bypass_mach_if_all_air", Mall, "-", "isen", "if the core takes nothing (core shut)")
    st("air:free_stream", p, T, mair, "air"); st("air:plenum", p0, T0, mair, "air"); [st(f"air:BYP_{i}", p0, T0, mb / 6, "air") for i in range(6)]
    # ================================================================ cooler
    C = geo("cooler"); He = lambda w, t, pr=V("p_he"): CP(w, "T", t, "P", pr, "Helium"); mh, Tc = V("mdot_he"), V("t_he_cold"); cph = He("C", 600); Tair2 = 420.0
    if C:
        N = C.TUBES; Do, Di = C.OD * 1e-3, C.ID * 1e-3; Lt = C.A0 / 2 * (C.PHI_O ** 2 - C.PHI_I ** 2) * 1e-3; r0, r1 = C.RHI * 1e-3, C.RHO * 1e-3; LX = C.NSTAGE * C.LM * 1e-3; Ao = N * pi * Do * Lt; Ai = N * pi * Di * Lt; ST = C.PX * 1e-3; SL = pi * (r1 ** 2 - r0 ** 2) * LX / (N * Lt) / ST; NL = (r1 - r0) / SL; Afr = 2 * pi * (r0 + r1) / 2 * LX; Amin = Afr * (ST - Do) / ST
        for k, v, un in (("cooler_tubes", N, "-"), ("cooler_tube_length", Lt, "m"), ("cooler_tube_bore", Di * 1e3, "mm"), ("cooler_tube_wall", (Do - Di) * 5e2, "mm"), ("cooler_outer_area", Ao, "m2"), ("cooler_total_tube_length", N * Lt / 1e3, "km"), ("cooler_rows_crossed", NL, "-")): M(k, v, un, "geometry: src/cooler.py")
        for _ in range(12):
            Tm = .5 * (T0 + Tair2); mu, k, cp = (CP(w, "T", Tm, "P", p0, "Air") for w in ("V", "L", "C")); Pr = mu * cp / k; Re = mc / Amin * Do / mu; Nu = (.35 * (ST / SL) ** .2 * Re ** .6 if Re >= 1000 else .51 * Re ** .5) * Pr ** .36; ho = Nu * k / Do
            Ch, Ca = mh * cph, mc * (CP("H", "T", T0, "P", p0, "Air") - CP("H", "T", Tair2, "P", p0, "Air")) / (T0 - Tair2); Thm = .5 * (Tc + Tc + Ca / Ch * (T0 - Tair2)); muh, kh, cp_h = (He(w, Thm) for w in ("V", "L", "C")); Reh = 4 * mh / N / (pi * Di * muh); hi_ = nu_pipe(Reh, muh * cp_h / kh) * kh / Di; UA = 1 / (1 / (ho * Ao) + log(Do / Di) / (2 * pi * 18 * N * Lt) + 1 / (hi_ * Ai))
            Cm, Cx = min(Ch, Ca), max(Ch, Ca); eps = eps_cf(UA / Cm, Cm / Cx); Qc = eps * Cm * (T0 - Tc); hx = CP("H", "T", T0, "P", p0, "Air") - Qc / mc; Tair2 = .5 * Tair2 + .5 * bis(lambda t: CP("H", "T", t, "P", p0, "Air") - hx, 250, 1900)
        Eu = .343 + 303 / Re - 7.17e4 / Re ** 2 + 8.8e6 / Re ** 3 - 3.8e8 / Re ** 4 if Re < 1e4 else .33; dpa = Eu * NL * .5 * (mc / Amin) ** 2 / CP("D", "T", Tm, "P", p0, "Air"); Thot = Tc + Qc / Ch; fr = 64 / Reh if Reh < 2300 else (.79 * log(max(Reh, 3000)) - 1.64) ** -2; vh = 4 * mh / N / (pi * Di ** 2 * He("D", Thm)); dph = (fr * Lt / Di + 1.5) * .5 * He("D", Thm) * vh ** 2
        for k_, v, un in (("cooler_air_reynolds", Re, "-"), ("cooler_air_coefficient", ho, "W/m2K"), ("cooler_helium_reynolds", Reh, "-"), ("cooler_helium_coefficient", hi_, "W/m2K"), ("cooler_UA", UA, "W/K"), ("cooler_NTU", UA / Cm, "-"), ("cooler_effectiveness", eps, "-"), ("cooler_heat", Qc, "W"), ("cooler_air_out_temperature", Tair2, "K"), ("cooler_helium_out_temperature", Thot, "K")): M(k_, v, un, "gni" if "helium_co" in k_ else "ntu" if k_.split("_")[1] in ("NTU", "effectiveness", "heat", "air", "helium") and "reyn" not in k_ and "coef" not in k_ else "zuk")
        M("cooler_air_pressure_drop", dpa, "Pa", "eu"); M("cooler_helium_tube_pressure_drop", dph, "Pa", "gni", "friction and one velocity head at each end; headers not included"); M("cooler_helium_needed_for_balanced_flow", Ca / cph, "kg/s", "ntu", "helium flow at which both streams have equal heat capacity"); hb = area(C.RHB, C.NMOD); vhd = mh / hb / He("D", Thot); M("cooler_header_helium_speed", vhd, "m/s", "-", "at the open end of 24 hot headers, all stages in line")
        if vhd / He("A", Thot) > .15: F("tight", f"cooler outer headers (bore {2 * C.RHB:.1f} mm, 24 in parallel): helium at {vhd:.0f} m/s; the far stages would get less helium")
    else: Qc, Thot, dpa = mc * 1.09e3 * (T0 - 400), 0, .1 * p0; Tair2 = 400.0; Thot = Tc + Qc / (mh * cph); F("open", "cooler module not present: heat duty assumed for 400 K air")
    p2 = p0 - dpa; st("air:CORE_AIR_IN", p2, Tair2, mc, "air")
    # ================================================================ hydrogen need, chambers in air mode
    g = gas(); At = area(L.CH_RT, L.N_CH); M("throat_area", At * 1e6, "mm2", "geometry: layout.py"); fst = 2 * 2.01588 / (31.9988 + 3.7619 * 28.0134 + .0447 * 39.948)
    def air_chamber(mfuel, Ta, Th):                                            # equilibrium chamber on compressed air and warm hydrogen
        y = dict(O2=.2314, N2=.7552, AR=.0134); y = {k: v * mc for k, v in y.items()}; y["H2"] = mfuel; t = sum(y.values()); h = (mc * (CP("H", "T", Ta, "P", 1e6, "Air") - CP("H", "T", 298.15, "P", 1e6, "Air")) + mfuel * h2_h(Th, 2e6)) / t; g2 = gas(); e = expand(equil(g2, {k: v / t for k, v in y.items()}, 1e6, h)); return e, t
    Thx = min(V("t_h2_air_max"), 800.0); phi = 1.0; Tair3 = 650.0; Pc_air = 1e6; p_h2 = V("p_h2_pump")
    pt = geo("core"); tip, hubr, nst = (float(pt.tip(pt.XS[0])), float(pt.hub(pt.XS[0])), len(pt.LEN)) if pt else (190.0, 95.0, None)
    for _ in range(15):
        e, mt = air_chamber(phi * fst * mc, Tair3, Thx); Pc_air = mt * e["cstar"] / At; p3 = Pc_air / (1 - V("air_line_loss")); pr = p3 / p2; dh = CP("C", "T", .5 * (Tair2 + Tair3), "P", p2, "Air") * Tair2 * (pr ** (.4 / 1.4) - 1) / V("eta_c"); Tair3 = Tair2 + dh / CP("C", "T", .5 * (Tair2 + Tair3), "P", p2, "Air"); Wc = mc * dh
        dT = Wc / (mh * cph); Tto = V("t_he_turbine") - dT; prt = (1 - dT / (V("eta_t") * V("t_he_turbine"))) ** -2.5; loss = V("he_loop_loss"); prc_ = prt * (1 + loss); Tci = Tc / (1 + (prc_ ** .4 - 1) / V("eta_circ")); Wci = mh * cph * (Tc - Tci); Qh = mh * cph * (V("t_he_turbine") - Thot); Qh2 = mh * cph * (Tto - Tci); Thx = min(V("t_h2_air_max"), Tto - V("dt_hx")); Tpump = 45.0; mH = Qh2 / (h2_h(Thx, p_h2) - h2_h(Tpump, p_h2)); phi = mH / (fst * mair)
    for k, v, un, s in (("air_mode_chamber_pressure", Pc_air, "Pa", "rocket"), ("air_mode_chamber_temperature", e["T0"], "K", "rocket"), ("compressor_pressure_ratio", pr, "-", "turbo"), ("compressor_out_temperature", Tair3, "K", "turbo"), ("compressor_power", Wc, "W", "turbo"), ("turbine_power_needed", Wc, "W", "turbo"), ("turbine_out_temperature", Tto, "K", "turbo"), ("turbine_pressure_ratio", prt, "-", "turbo"), ("circulator_power", Wci, "W", "turbo"), ("circulator_in_temperature", Tci, "K", "turbo"), ("heater_heat_air_mode", Qh, "W", "turbo"), ("heat_to_hydrogen_air_mode", Qh2, "W", "turbo"), ("hydrogen_flow_air_mode", mH, "kg/s", "turbo"), ("fuel_to_stoichiometric_ratio", phi, "-", "turbo")): M(k, v, un, s)
    M("loop_heat_balance_error", (Qc + Qh + Wci - Wc - Qh2) / Qh2, "-", "turbo", "heat and work in minus out; zero by construction")
    if phi > 1.3: F("tight", f"air mode: cooling the helium takes {mH:.2f} kg/s hydrogen, {phi:.2f} times what the captured air can burn; the surplus leaves unburned")
    M("specific_impulse_note_air", None, "-", "-", "no air-breathing thrust is claimed: intake drag and nozzle flow are not calculated")
    ann = pi * (tip ** 2 - hubr ** 2) * 1e-6; vax = mc / (ann * CP("D", "T", Tair2, "P", p2, "Air")); rpm = getattr(pt, "RPM", None) or V("u_tip") / (tip * 1e-3) * 60 / (2 * pi); own = bool(getattr(pt, "RPM", None)); utip = rpm * pi / 30 * tip * 1e-3; speeds["main_shaft"] = round(rpm); M("main_shaft_speed", rpm, "rpm", "turbo", "RPM in src/core.py" if own else "from the assumed tip speed and the built tip radius"); M("compressor_tip_speed", utip, "m/s", "turbo"); M("compressor_inlet_axial_speed", vax, "m/s", "isen"); M("compressor_flow_coefficient", vax / utip, "-", "turbo", "axial speed / tip speed; 0.4-0.7 is usual for a first stage")
    if vax / utip < .3: F("tight", f"compressor inlet passage is larger than Mach 5 needs (flow coefficient {vax / V('u_tip'):.2f}); it suits low speed, where the air is thinner behind the intake, and would be far off its best point here")
    if nst: M("compressor_stage_loading", dh / nst / utip ** 2, "-", "turbo", f"{nst} stages in src/core.py; below about 0.45 is usual")
    if pt: rm = .5 * (80 + 105); um = rpm * 2 * pi / 60 * rm * 1e-3; ntb = 2; load = Wc / mh / ntb / um ** 2; M("turbine_stage_loading", load, "-", "turbo", "two stages, mean blade radius 92.5 mm read from src/core.py turbine(); 1-2 is usual, about 2.5 the practical limit"); (F("undersized", f"helium turbine: two stages at {um:.0f} m/s blade speed would need a stage loading of {load:.1f} (practical limit about 2.5): it needs {int(np.ceil(load * 2 / 2.2))} stages, a larger radius or a faster shaft") if load > 2.5 else None)
    vol = pi * L.POD_R ** 2 * (L.X_POD1 - L.X_POD0) * 1e-6; M("circulator_pod_volume", vol, "litre", "geometry: layout.py", "largest pod, everything included")
    if Wci > 2e5: F("undersized", f"helium circulator: needs about {Wci / 1e6:.1f} MW; the electric motor drawn in its pod ({vol:.0f} litres with pump and casing) could give only a small part of that. A real engine would drive it with a turbine")
    # air mode line speeds
    def pipe(key, mdot, port, n, p_, T_, fluid, gam, R, lim, name, r=None):
        ri = r if r is not None else L.P[port]["ri"]; Mx = duct_mach(mdot, area(ri, n), p_, T_, gam, R); M(key, Mx, "-", "isen", f"{n} x bore {2 * ri:g} mm, {mdot:.2f} kg/s of {fluid} at {p_ / 1e6:.2f} MPa, {T_:.0f} K")
        if Mx is None or Mx > lim: need = ri * sqrt(mdot / (area(ri, n) * p_ / sqrt(T_) * flowfun(.3, gam, R))); F("undersized" if Mx is None or Mx > .6 else "tight", f"{name}: bore {2 * ri:g} mm gives {'choked flow (more than Mach 1 needed)' if Mx is None else f'Mach {Mx:.2f}'}; Mach 0.3 needs bore {2 * need:.0f} mm")
        return Mx
    pipe("air_pipe_mach", mc, "AIR_OUT_0", 6, p3, Tair3, "air", 1.37, RA, .45, "six air pipes, compressor to chamber ring"); ch = geo("chambers")
    if ch: pipe("chamber_air_branch_mach", mc, None, 12, p3, Tair3, "air", 1.37, RA, .45, "air branch into each chamber", r=ch.AR_B)
    RH = 4124.2; phe = V("p_he") * (1 - loss / 2)
    pipe("helium_hot_pipe_mach", mh, "HE_HOT_OUT", 1, phe, Thot, "helium", 5 / 3, 2077.1, .3, "helium pipe, cooler to heater"); pipe("helium_turbine_pipe_mach", mh, "TURB_HE_IN", 1, phe, V("t_he_turbine"), "helium", 5 / 3, 2077.1, .3, "helium pipe, heater to turbine"); pipe("helium_turbine_exit_mach", mh, "TURB_HE_OUT", 1, phe / prt, Tto, "helium", 5 / 3, 2077.1, .3, "helium pipe, turbine to exchanger B")
    [st("air:" + k, pp, tt, mh, "helium") for k, pp, tt in (("HE_COLD_IN", V("p_he"), Tc), ("HE_HOT_OUT", phe, Thot), ("HTR_HE_IN", phe, Thot), ("HTR_HE_OUT", phe * .98, V("t_he_turbine")), ("TURB_HE_IN", phe * .98, V("t_he_turbine")), ("TURB_HE_OUT", phe * .98 / prt, Tto), ("HXB_HE_IN", phe * .98 / prt, Tto), ("CIRC_IN", V("p_he") / prc_, Tci), ("HXA_HE_OUT", V("p_he") / prc_, Tci), ("CIRC_OUT", V("p_he"), Tc))]
    Tmid = .5 * (Tto + Tci); [st("air:" + k, V("p_he") / prc_ * 1.02, Tmid, mh, "helium") for k in ("HXB_HE_OUT", "HXA_HE_IN")]; [st(f"air:AIR_OUT_{i}", p3, Tair3, mc / 6, "air") for i in range(6)]; [st(f"air:AIR_IN_{i}", p3 * .97, Tair3, mc / 6, "air") for i in range(6)]; st("air:chambers", Pc_air, e["T0"], mt, "combustion gas")
    st("air:HXA_H2_IN", p_h2, Tpump, mH, "hydrogen"); hm = h2_h(Tpump, p_h2) + .5 * (h2_h(Thx, p_h2) - h2_h(Tpump, p_h2)); Tm2 = bis(lambda t: h2_h(t, p_h2) - hm, 30, 900); [st("air:" + k, p_h2 * .97, Tm2, mH, "hydrogen") for k in ("HXA_H2_OUT", "HXB_H2_IN")]; st("air:HXB_H2_OUT", p_h2 * .94, Thx, mH, "hydrogen")
    # ================================================================ rocket mode
    pc, of = V("pc"), V("of"); hL = h2_h(20.3, V("p_tank")); hO = CP("H", "T", 90.2, "P", V("p_tank"), "Oxygen") - CP("H", "T", 298.15, "P", 1e5, "Oxygen"); e = expand(equil(g, dict(H2=1 / (1 + of), O2=of / (1 + of)), pc, (hL + of * hO) / (1 + of))); mdot = pc * At / e["cstar"]; mH2 = mdot / (1 + of); mO = mdot - mH2
    epsb = (L.CH_RE / L.CH_RT) ** 2; nb = e["noz"](epsb); Fb = mdot * nb["ve"] + nb["pe"] * At * epsb; ct_ = radians(L.CANT); Fmin = Fb * cos(ct_)
    X = L.XF + L.L_EXIT * cos(ct_); Rx = L.RF - L.L_EXIT * sin(ct_); Rlip = Rx + L.CH_RE * cos(ct_); epsp = (pi * Rlip ** 2 * 1e-6) / At; np_ = e["noz"](epsp); Fp = mdot * np_["ve"] + np_["pe"] * At * epsp; gm = .5 * (nb["gam"] + np_["gam"]); tilt = degrees(pm(np_["M"], gm) - pm(nb["M"], gm))
    for k, v, un, s, n in (("rocket_chamber_temperature", e["T0"], "K", "rocket", ""), ("rocket_characteristic_velocity", e["cstar"], "m/s", "rocket", ""), ("rocket_mass_flow", mdot, "kg/s", "rocket", ""), ("rocket_hydrogen_flow", mH2, "kg/s", "rocket", ""), ("rocket_oxygen_flow", mO, "kg/s", "rocket", ""), ("bell_area_ratio", epsb, "-", "geometry: layout.py", ""), ("bell_exit_mach", nb["M"], "-", "rocket", ""), ("bell_exit_pressure", nb["pe"], "Pa", "rocket", ""),
        ("vacuum_thrust_bells_only", Fmin, "N", "rocket", "lower bound: twelve bells at 10 deg, nothing gained on the plug"), ("vacuum_isp_bells_only", Fmin / mdot / G0, "s", "rocket", "lower bound"), ("plug_area_ratio", epsp, "-", "plug", f"circle through the outer lips (r {Rlip:.0f} mm) over throat area"), ("vacuum_thrust_ideal_plug", Fp, "N", "rocket", "upper bound: perfect expansion to the plug area ratio, no losses at all"), ("vacuum_isp_ideal_plug", Fp / mdot / G0, "s", "rocket", "upper bound; losses not included"), ("plug_exit_mach_ideal", np_["M"], "-", "plug", ""), ("plug_turning_angle_needed", tilt, "deg", "plug", f"angle between bell and axis for ideal full expansion; built: {L.CANT:g} deg")): M(k, v, un, s, n)
    if tilt > L.CANT + 5: F("tight", f"plug: ideal expansion to the full lip circle needs the jets tilted {tilt:.0f} deg inward; they are tilted {L.CANT:g} deg, so the plug only recovers part of the gain between {Fmin / mdot / G0:.0f} and {Fp / mdot / G0:.0f} s")
    # pumps and turbines
    fH = V("h2_heater_fraction"); mt_ = fH * mH2; dpH, dpO = p_h2 - V("p_tank"), V("p_lox_pump") - V("p_tank"); rH, rO = 70.8, 1141.0; WH, WO = mH2 * dpH / (rH * V("eta_pump")), mO * dpO / (rO * V("eta_pump")); Tp = CP("T", "H", CP("H", "T", 20.3, "P", V("p_tank"), "Hydrogen") + WH / mH2, "P", p_h2, "Hydrogen"); pi_ = V("p_h2_turb_out") / (p_h2 * .90)
    Tb = 400.0
    for _ in range(20): cpH = h2("C", Tb, 8e6); Tb = (WH + WO) / (mt_ * cpH * V("eta_tp") * (1 - pi_ ** (.4 / 1.4)))
    Tte = Tb - (WH + WO) / (mt_ * cpH); QB = mH2 * (h2_h(Tb, p_h2) - h2_h(Tp, p_h2))
    M("hydrogen_pump_power", WH, "W", "turbo"); M("oxygen_pump_power", WO, "W", "turbo"); M("hydrogen_temperature_needed_for_pump_turbines", Tb, "K", "turbo", "so that half the hydrogen can drive both pumps"); M("heat_to_hydrogen_rocket_mode", QB, "W", "turbo")
    # heater burner: hydrogen + a little oxygen, gives QB to the helium and leaves at t_gas
    wat = -241.826e6 / 18.01528; hw = lambda t: wat + CP("H", "T", t, "P", 1e4, "Water") - CP("H", "T", 298.15, "P", 2e3, "Water"); tg = V("t_gas"); x = bis(lambda x: mt_ * h2_h(Tte, 6e6) + x * hO - QB - ((mt_ - x / 7.9367) * h2_h(tg, 5e6) + x * (1 + 1 / 7.9367) * hw(tg)), 0, 7.9 * mt_); M("heater_oxygen_flow_rocket_mode", x, "kg/s", "rocket", "burned with part of the hydrogen; water vapour as ideal gas"); mg = mt_ + x; n_ = (mt_ - x / 7.9367) / 2.01588 + x * 1.12600 / 18.01528; mwg = mg / n_; M("hot_gas_flow", mg, "kg/s", "rocket"); M("hot_gas_molar_mass", mwg, "kg/kmol", "rocket")
    if x > .9 * 7.9367 * mt_: F("undersized", "heater cannot give the heat needed even with all its hydrogen burned")
    Rg = RU / mwg; pipe("hot_gas_pipe_mach", mg, "HTR_GAS_OUT", 1, V("p_gas"), tg, "hot gas", 1.36, Rg, .45, "hot gas pipe, heater to fuel ring"); rr = L.RING["fuelgas"]; pipe("fuel_ring_mach", mg / 2, None, 1, V("p_gas"), tg, "hot gas", 1.36, Rg, .45, "fuel ring (half the flow each way)", r=rr[2] - rr[3])
    if ch: pipe("chamber_gas_branch_mach", mg, None, 12, V("p_gas"), tg, "hot gas", 1.36, Rg, .45, "hot gas branch into each chamber", r=ch.FU_B)
    pipe("exchanger_outlet_mach", mH2, "HXB_H2_OUT", 1, p_h2 * .94, Tb, "hydrogen", 1.4, RH, .45, "hydrogen pipe after exchanger B"); pipe("pump_turbine_inlet_mach", mt_ / 2, "H2_TURB_IN", 1, p_h2 * .9, Tb, "hydrogen", 1.4, RH, .45, "hydrogen feed of each pump turbine"); pipe("heater_hydrogen_inlet_mach", mt_, "HTR_H2_IN", 1, V("p_h2_turb_out"), Tte, "hydrogen", 1.4, RH, .45, "hydrogen pipe into the heater")
    pipe("cooling_ring_inlet_mach", mH2 - mt_, "COOL_RING_IN", 1, p_h2 * .9, Tb, "hydrogen", 1.4, RH, .45, "hydrogen pipe into the cooling ring"); rr = L.RING["coolant"]; pipe("cooling_ring_mach", (mH2 - mt_) / 2, None, 1, p_h2 * .9, Tb, "hydrogen", 1.4, RH, .45, "cooling ring (half the flow each way)", r=rr[2] - rr[3])
    def liq(key, mdot, r, n, rho_, name, lim): v = mdot / (rho_ * area(r, n)); M(key, v, "m/s", "isen", f"{n} x bore {2 * r:g} mm"); (F("tight", f"{name}: {v:.0f} m/s in bore {2 * r:g} mm; {lim} m/s would need bore {2 * r * sqrt(v / lim):.0f} mm") if v > lim else None); return v
    liq("hydrogen_pump_inlet_speed", mH2, L.P["H2_PUMP_IN"]["ri"], 1, rH, "hydrogen pump inlet", 25); liq("hydrogen_pump_outlet_speed", mH2, L.P["H2_PUMP_OUT"]["ri"], 1, 72, "hydrogen pump outlet", 60); liq("oxygen_pump_inlet_speed", mO + x, L.P["LOX_PUMP_IN"]["ri"], 1, rO, "oxygen pump inlet", 10); liq("oxygen_pump_outlet_speed", mO + x, L.P["LOX_PUMP_OUT"]["ri"], 1, rO, "oxygen pump outlet", 30); liq("oxygen_heater_branch_speed", x, L.P["HTR_LOX_IN"]["ri"], 1, rO, "oxygen branch to the heater", 30)
    if ch: liq("oxygen_injector_post_speed", mO, ch.POST_B, 12 * ch.N_ELEM, rO, "oxygen injector posts", 35)
    pm_ = geo("pumps"); 
    Uh = sqrt(dpH / 2 / (rH * V("psi"))); r2 = getattr(pm_, "H2_WHEEL_R", None) or wheel("h2"); M("hydrogen_wheel_tip_speed_needed", Uh, "m/s", "turbo", "two wheels in line" + (f" of radius {r2:.0f} mm (built)" if r2 else "")); Uo = sqrt(dpO / (rO * V("psi"))); r3 = getattr(pm_, "LOX_WHEEL_R", None) or wheel("lox"); M("oxygen_wheel_tip_speed_needed", Uo, "m/s", "turbo", "one wheel" + (f" of radius {r3:.0f} mm (built)" if r3 else ""))
    for nm, U_, r_, names in (("hydrogen_pump", Uh, r2, ("RPM_H2", "H2_RPM", "RPM_HYDROGEN")), ("oxygen_pump", Uo, r3, ("RPM_LOX", "LOX_RPM", "RPM_OXYGEN"))):
        rp = next((getattr(pm_, x_) for x_ in names if hasattr(pm_, x_)), None); D_ = getattr(pm_, "RPM", None)
        if rp is None and isinstance(D_, dict): rp = next((v for k, v in D_.items() if k.lower().startswith(("h2", "hyd") if nm[0] == "h" else ("lox", "oxy", "o2"))), None)
        elif rp is None and isinstance(D_, (int, float)) and nm[0] == "h": rp = D_
        if r_: need = U_ / (r_ * 1e-3) * 30 / pi; M(nm + "_speed_needed", need, "rpm", "turbo", "speed at which the built wheel gives the pressure"); speeds[nm] = round(rp or need); M(nm + "_speed", speeds[nm], "rpm", "turbo", "RPM in src/pumps.py" if rp else "no RPM constant in src/pumps.py: needed speed used"); dp_ = (2 if nm[0] == "h" else 1) * V("psi") * (rH if nm[0] == "h" else rO) * (speeds[nm] * pi / 30 * r_ * 1e-3) ** 2; M(nm + "_pressure_rise_at_speed", dp_, "Pa", "turbo"); (F("undersized", f"{nm.replace('_', ' ')}: at {speeds[nm]:,} rpm the built wheels give {dp_ / 1e6:.1f} MPa, {(dpH if nm[0] == 'h' else dpO) / 1e6:.1f} MPa needed; that takes {need:,.0f} rpm") if dp_ < .9 * (dpH if nm[0] == "h" else dpO) else None)
    # ---- exchangers
    H = geo("heat")
    if H and hasattr(H, "LAYERS"):
        n = sum(q[1] for q in H.LAYERS); Ax = sum(q[1] * pi * 2 * H.RT * 1e-3 * sqrt(H.LEFF ** 2 + (q[0] * 2 * pi * q[2] * 6 / q[1]) ** 2) * 1e-3 for q in H.LAYERS); M("exchanger_tubes_each", n, "-", "geometry: src/heat.py"); M("exchanger_area_each", Ax, "m2", "geometry: src/heat.py")
        for mode, mq, tq, ti, Q, to in (("air", mH, .5 * (Tpump + Thx), Tto, Qh2, Thx), ("rocket", mH2, .5 * (Tp + Tb), None, QB, Tb)):
            muq, kq, cq = (h2(w, tq, p_h2) for w in ("V", "L", "C")); Rq = 4 * mq / n / (pi * 2 * H.RTI * 1e-3 * muq); hq = nu_pipe(Rq, muq * cq / kq) * kq / (2 * H.RTI * 1e-3); As = pi * ((H.RSL if hasattr(H, "RSL") else 69) ** 2) * 1e-6 * .35; tH = 600.0; muh, kh, ch_ = (He(w, tH, 6e6) for w in ("V", "L", "C")); Rs = mh / As * 2 * H.RT * 1e-3 / muh; hs_ = .35 * Rs ** .6 * (muh * ch_ / kh) ** .36 * kh / (2 * H.RT * 1e-3); U_ = 1 / (1 / hs_ + H.RT / H.RTI / hq); UAx = 2 * U_ * Ax
            if mode == "air": d1, d2 = Tto - Thx, Tci - Tpump; lm = (d2 - d1) / log(d2 / d1); need = Q / lm
            else: lm = 250.0; need = Q / lm
            M(f"exchangers_UA_built_{mode}", UAx, "W/K", "gni", "both exchangers; helium side as a tube bank with an assumed 35 % open area"); M(f"exchangers_UA_needed_{mode}", need, "W/K", "ntu", "mean temperature difference " + f"{lm:.0f} K" + (" (assumed)" if mode == "rocket" else ""))
            if need > 1.2 * UAx: F("undersized", f"exchangers A+B, {mode} mode: need {need / 1e3:.0f} kW/K, built about {UAx / 1e3:.0f} kW/K ({Ax * 2:.1f} m2 in both): about {need / UAx:.0f} times too small; real units would use thousands of hair-thin tubes like the cooler")
    # states, rocket
    for k, v in {"H2_TANK": (V("p_tank"), 20.3, mH2, "hydrogen"), "H2_PUMP_IN": (V("p_tank"), 20.3, mH2, "hydrogen"), "H2_PUMP_OUT": (p_h2, Tp, mH2, "hydrogen"), "HXA_H2_IN": (p_h2, Tp, mH2, "hydrogen"), "HXB_H2_OUT": (p_h2 * .94, Tb, mH2, "hydrogen"), "H2_TURB_IN": (p_h2 * .9, Tb, mt_ * WH / (WH + WO), "hydrogen"), "LOX_TURB_IN": (p_h2 * .9, Tb, mt_ * WO / (WH + WO), "hydrogen"), "H2_TURB_OUT": (V("p_h2_turb_out"), Tte, mt_ * WH / (WH + WO), "hydrogen"), "LOX_TURB_OUT": (V("p_h2_turb_out"), Tte, mt_ * WO / (WH + WO), "hydrogen"),
        "HTR_H2_IN": (V("p_h2_turb_out"), Tte, mt_, "hydrogen"), "HTR_LOX_IN": (V("p_lox_pump"), 95, x, "oxygen"), "HTR_GAS_OUT": (V("p_gas"), tg, mg, "hot gas"), "FUEL_RING_IN": (V("p_gas"), tg, mg, "hot gas"), "COOL_RING_IN": (p_h2 * .9, Tb, mH2 - mt_, "hydrogen"), "LOX_TANK": (V("p_tank"), 90.2, mO + x, "oxygen"), "LOX_PUMP_IN": (V("p_tank"), 90.2, mO + x, "oxygen"), "LOX_PUMP_OUT": (V("p_lox_pump"), 95, mO + x, "oxygen"), "LOX_RING_IN": (V("p_lox_pump") * .95, 95, mO, "oxygen"), "chambers": (pc, e["T0"], mdot, "combustion gas"), "bell_exit": (nb["pe"], nb["T"], mdot, "combustion gas")}.items(): st("rocket:" + k, *v)
    # the remaining ports, so that every port of layout.py has a state in at least one mode
    hmr = .5 * (h2_h(Tp, p_h2) + h2_h(Tb, p_h2)); Tmr = bis(lambda t: h2_h(t, p_h2) - hmr, 25, 900); [st("rocket:" + k, p_h2 * .97, Tmr, mH2, "hydrogen") for k in ("HXA_H2_OUT", "HXB_H2_IN")]; pf = V("plug_share") * (mH2 - mt_); st("rocket:PLUG_H2_IN", p_h2 * .9, Tb, pf, "hydrogen"); S["rocket:COOL_RING_IN"]["mdot_kg_s"] = round(mH2 - mt_ - pf, 4)
    for k, v in (("H2_TANK", (V("p_tank"), 20.3)), ("H2_PUMP_IN", (V("p_tank"), 20.3)), ("H2_PUMP_OUT", (p_h2, Tpump))): st("air:" + k, *v, mH, "hydrogen")
    mbf = mH * mb / mair; [st(f"air:BYPFUEL_{i}", p_h2 * .85, Thx, mbf / 6, "hydrogen") for i in range(6)]; pipe("bypass_fuel_pipe_mach", mbf / 6, "BYPFUEL_0", 1, p_h2 * .85, Thx, "hydrogen", 1.4, RH, .45, "hydrogen pipe to each bypass burner")
    miss = [k for k in L.P if f"air:{k}" not in S and f"rocket:{k}" not in S]
    if miss: F("open", "no state calculated for ports " + ", ".join(miss))
    # ================================================================ stress
    def hoop(key, name, pr_, r, t, allow, mat, why=""):
        s = pr_ * r / t; M(key, s, "Pa", "stress", f"{name}: {pr_ / 1e6:.2f} MPa, bore radius {r:g} mm, wall {t:g} mm; {mat}, yield about {allow / 1e6:.0f} MPa {why}, margin factor {allow / s:.1f}"); (F("undersized", f"{name}: hoop stress {s / 1e6:.0f} MPa against yield {allow / 1e6:.0f} MPa") if s > allow / 1.5 else None)
    hoop("stress_cooler_casing", "cooler casing", p0, L.RA_OUT, L.RA_OUT_OD - L.RA_OUT, 550e6, "Ti-6Al-4V, warm", "(memory value)"); hoop("stress_air_ring", "air ring", p3, L.RING["air"][2] - L.RING["air"][3], L.RING["air"][3], 896e6, "Inconel 718 at 650 C"); hoop("stress_oxygen_ring", "oxygen ring", V("p_lox_pump"), L.RING["lox"][2] - L.RING["lox"][3], L.RING["lox"][3], 1000e6, "Inconel 718, cold", "(memory value)"); hoop("stress_fuel_ring", "fuel ring", V("p_gas"), L.RING["fuelgas"][2] - L.RING["fuelgas"][3], L.RING["fuelgas"][3], 896e6, "Inconel 718 at 650 C", "(gas is hotter)")
    hq = L.P["TURB_HE_IN"]; hoop("stress_hot_helium_pipe", "hot helium pipe", V("p_he"), hq["ri"], hq["ro"] - hq["ri"], 300e6, "Inconel 625 at 950 K", "(memory value; creep not checked)"); hq = L.P["H2_PUMP_OUT"]; hoop("stress_hydrogen_pump_pipe", "hydrogen pump outlet pipe", p_h2, hq["ri"], hq["ro"] - hq["ri"], 400e6, "Inconel 625, cold", "(memory value)")
    if C: hoop("stress_cooler_tube", "cooler tube", V("p_he"), C.ID / 2, (C.OD - C.ID) / 2, 250e6, "Inconel 625 at 1100 K", "(memory value; creep not checked)")
    if ch: hoop("stress_chamber_jacket", "chamber jacket (carries chamber and coolant pressure)", p_h2 * .9, L.CH_RI + ch.HOTWALL + ch.CH_DEPTH, ch.JK, 1000e6, "Inconel 718, cold side", "(memory value)")
    dx, dr = L.STRUT1[0] - L.STRUT0[0], L.STRUT0[1] - L.STRUT1[1]; Ls = sqrt(dx * dx + dr * dr); ang = atan(dr / dx); Fs = Fp / 12 / cos(ang); src = "assumed 3 mm wall titanium"; EI = 110e9 * pi / 4 * ((L.R_STRUT * 1e-3) ** 4 - ((L.R_STRUT - 3) * 1e-3) ** 4); ar = pi * (L.R_STRUT ** 2 - (L.R_STRUT - 3) ** 2)
    try:
        it = [q for q in json.load(open(f"{ROOT}/out/_cache/thrust/meta.json"))["items"] if q["id"].startswith("thrust_strut_tube")][0]; z = np.load(f"{ROOT}/out/_cache/thrust/{it['proto']}.npz")["v"]; ax = int(np.argmax(np.ptp(z, axis=0))); ro = np.ptp(z, axis=0)[(ax + 1) % 3] / 2; lt = np.ptp(z[:, ax]); ar = it["volume_mm3"] / lt; ri_ = sqrt(max(0, ro ** 2 - ar / pi)); E = 70e9 if "Carbon" in it["material"] else 110e9; EI = E * pi / 4 * (ro ** 4 - ri_ ** 4) * 1e-12; src = f"built tube: outside {2 * ro:.1f} mm, mean wall {ro - ri_:.1f} mm, {it['material']}, E {E / 1e9:.0f} GPa (memory value, laminate dependent)"
    except Exception: pass
    Pcr = pi ** 2 * EI / (Ls * 1e-3) ** 2; M("strut_load", Fs, "N", "stress", "upper-bound thrust shared by 12 struts"); M("strut_buckling_load", Pcr, "N", "stress", f"length {Ls:.0f} mm, pinned; {src}"); M("strut_buckling_factor", Pcr / Fs, "-", "stress"); M("strut_stress", Fs / ar * 1e6, "Pa", "stress")
    if Pcr / Fs < 1.5: F("undersized", f"thrust struts: Euler load is only {Pcr / Fs:.1f} times the thrust load")
    lim = ["Steady-state, one-dimensional, single design points; nothing was tested.", "No air-breathing thrust or fuel economy is calculated.", "In rocket mode the helium loop only carries heat from the heater to the hydrogen; with no air to compress the helium turbine must be bypassed or idled, and the geometry shows no bypass for that.", "In air mode the heater still needs some hydrogen and a little oxygen; that oxygen is not in the balance.", "No chamber wall temperature, no plug wall temperature, no creep, fatigue, vibration or thermal stress.",
           "Web pages could not be opened from this machine; formulas were checked against search-result extracts where marked, otherwise they are textbook knowledge from memory.", "Off-design behaviour (take-off to Mach 5) is not calculated."]
    out = dict(status=STATUS, metrics=m, inputs={k: v["value"] for k, v in ASSUMED.items()}, assumed=ASSUMED, sources=SRC, limitations=lim, findings=find, states=S, speeds=speeds); return out
FMT = lambda v, u: "-" if v is None else f"{v / 1e6:.2f} MPa" if u == "Pa" and abs(v) >= 1e5 else f"{v / 1e3:.2f} kPa" if u == "Pa" else f"{v / 1e6:.2f} MW" if u == "W" else f"{v / 1e3:.1f} kW/K" if u == "W/K" else f"{v / 1e3:.0f} kN" if u == "N" else f"{v:,.0f} {u}" if abs(v) >= 1000 else f"{v:.3g}" + ("" if u == "-" else " " + u)
def write(r):
    o = ["# Calculations", "", f"**{r['status'].capitalize()}.** Textbook formulas on the geometry in `src/layout.py` and the module files. Made by `python3 src/calcs.py`; do not edit by hand. This is a display concept: the numbers check that the parts are in sensible proportion, they are not performance claims.", "", "## Where the numbers do not close", ""] + ([f"- **{q['level']}**: {q['text']}" for q in r["findings"]] or ["- nothing found"]) + ["", "## Values chosen by us", "", "| Name | Value | Why |", "|---|---|---|"] + [f"| {k} | {FMT(v['value'], v['unit'])} | {v['source'].replace('design choice: ', '')} |" for k, v in r["assumed"].items()]
    o += ["", "## Results", "", "| Quantity | Value | Source | Note |", "|---|---|---|---|"] + [f"| {k.replace('_', ' ')} | {FMT(v['value'], v['unit'])} | {v['source']} | {v.get('note', '')} |" for k, v in r["metrics"].items()] + ["", "## Shaft speeds", ""] + [f"- {k.replace('_', ' ')}: {v:,} rpm" for k, v in r["speeds"].items()] + ["", "## Sources", ""] + [f"- **{k}**: {v}" for k, v in r["sources"].items()] + ["", "## Limits", ""] + [f"- {x}" for x in r["limitations"]]
    open(f"{ROOT}/CALCS.md", "w").write("\n".join(o) + "\n")
if __name__ == "__main__":
    r = run(); os.makedirs(f"{ROOT}/checks", exist_ok=True); json.dump(r, open(f"{ROOT}/checks/calcs.json", "w"), indent=1); write(r)
    for k, v in r["metrics"].items(): print(f"{k:48s} {FMT(v['value'], v['unit'])}")
    [print("FINDING", q["level"], q["text"]) for q in r["findings"]]; print(r["speeds"])
