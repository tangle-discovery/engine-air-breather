# Calculations

**Calculated, not tested.** Textbook formulas on the geometry in `src/layout.py` and the module files. Made by `python3 src/calcs.py`; do not edit by hand. This is a display concept: the numbers check that the parts are in sensible proportion, they are not performance claims.

## Where the numbers do not close

- **tight**: cooler outer headers (bore 12.8 mm, 24 in parallel): helium at 274 m/s; the far stages would get less helium
- **tight**: air mode: cooling the helium takes 1.68 kg/s hydrogen, 2.25 times what the captured air can burn; the surplus leaves unburned
- **tight**: compressor inlet passage is larger than Mach 5 needs (flow coefficient 0.17); it suits low speed, where the air is thinner behind the intake, and would be far off its best point here
- **undersized**: helium turbine: two stages at 188 m/s blade speed would need a stage loading of 7.2 (practical limit about 2.5): it needs 7 stages, a larger radius or a faster shaft
- **undersized**: helium circulator: needs about 1.9 MW; the electric motor drawn in its pod (19 litres with pump and casing) could give only a small part of that. A real engine would drive it with a turbine
- **tight**: plug: ideal expansion to the full lip circle needs the jets tilted 29 deg inward; they are tilted 10 deg, so the plug only recovers part of the gain between 375 and 435 s
- **tight**: hot gas pipe, heater to fuel ring: bore 64 mm gives Mach 0.50; Mach 0.3 needs bore 79 mm
- **undersized**: exchangers A+B, air mode: need 147 kW/K, built about 61 kW/K (4.6 m2 in both): about 2 times too small; real units would use thousands of hair-thin tubes like the cooler
- **undersized**: exchangers A+B, rocket mode: need 138 kW/K, built about 86 kW/K (4.6 m2 in both): about 2 times too small; real units would use thousands of hair-thin tubes like the cooler

## Values chosen by us

| Name | Value | Why |
|---|---|---|
| mach | 5 | switch-over speed named in the concept |
| altitude_km | 26 km | dynamic pressure near 38 kPa |
| recovery | 0.3 | total pressure kept by the intake; must lie between the single-normal-shock and the MIL-spec bounds computed here |
| core_fraction | 0.5 | share of the captured air that goes through the cooler and compressor; the rest goes to the six bypass burners |
| t_he_cold | 330 K | helium entering the cooler |
| t_he_turbine | 950 K | helium entering the turbine, limited by nickel alloy pipes |
| mdot_he | 6 kg/s | helium circulating |
| p_he | 10.00 MPa | helium pressure after the circulator |
| he_loop_loss | 0.12 | pressure lost round the loop without the turbine |
| eta_c | 0.85 | compressor efficiency |
| eta_t | 0.87 | helium turbine efficiency |
| eta_circ | 0.8 | circulator efficiency |
| eta_pump | 0.7 | pump efficiency |
| eta_tp | 0.6 | pump-turbine efficiency |
| psi | 0.55 | pump head coefficient per stage |
| u_tip | 380 m/s | blade tip speed of compressor stage 1 |
| air_line_loss | 0.1 | pressure lost between compressor and chambers |
| dt_hx | 60 K | smallest temperature difference at the warm end of the exchangers |
| pc | 4.00 MPa | rocket chamber pressure |
| of | 6 | rocket oxygen/hydrogen mass ratio |
| h2_heater_fraction | 0.5 | share of the rocket hydrogen that passes the pump turbines and the heater |
| p_h2_pump | 10.00 MPa | hydrogen pump outlet, 2.5 x chamber pressure |
| plug_share | 0.15 | share of the cooling hydrogen sent to the plug wall |
| p_lox_pump | 7.00 MPa | oxygen pump outlet, 1.75 x chamber pressure |
| p_h2_turb_out | 5.80 MPa | hydrogen after the pump turbines, enough to enter the heater |
| p_gas | 4.90 MPa | hot gas after the heater, 20 % above the chamber |
| t_gas | 900 K | hot gas leaving the heater |
| p_tank | 0.30 MPa | tank pressure |
| t_h2_air_max | 850 K | highest hydrogen temperature allowed |

## Results

| Quantity | Value | Source | Note |
|---|---|---|---|
| ambient temperature | 223 K | atm |  |
| ambient pressure | 2.19 kPa | atm |  |
| flight speed | 1,495 m/s | atm |  |
| dynamic pressure | 38.30 kPa | atm |  |
| cone shock angle | 20 deg | tm |  |
| cone surface mach | 3.84 | tm |  |
| shock radius at lip | 400 mm | tm |  |
| lip radius | 400 mm | layout |  |
| air captured | 25.7 kg/s | isen | free-stream tube of the lip radius; full capture because the cone shock meets the lip |
| stagnation temperature | 1,253 K | isen | real-gas air (heat capacity rises with temperature); the constant-heat formula gives 1335 K |
| ideal total pressure | 1.27 MPa | isen |  |
| recovery lower bound | 0.136 | tm | cone shock then one normal shock at cone-surface Mach number |
| recovery upper bound | 0.513 | rec |  |
| plenum pressure | 0.38 MPa | isen | assumed recovery 0.30 |
| mach plane A | 0.101 | isen |  |
| core air | 12.9 kg/s | - |  |
| bypass air | 12.9 kg/s | - |  |
| bypass mach plane B | 0.227 | isen | six ducts at the cooler's rear wall |
| bypass mach if all air | 0.51 | isen | if the core takes nothing (core shut) |
| cooler tubes | 18,432 - | geometry: src/cooler.py |  |
| cooler tube length | 0.674 m | geometry: src/cooler.py |  |
| cooler tube bore | 1.4 mm | geometry: src/cooler.py |  |
| cooler tube wall | 0.3 mm | geometry: src/cooler.py |  |
| cooler outer area | 78 m2 | geometry: src/cooler.py |  |
| cooler total tube length | 12.4 km | geometry: src/cooler.py |  |
| cooler rows crossed | 33.4 | geometry: src/cooler.py |  |
| cooler air reynolds | 960 | zuk |  |
| cooler air coefficient | 435 W/m2K | zuk |  |
| cooler helium reynolds | 10,382 - | zuk |  |
| cooler helium coefficient | 4,808 W/m2K | gni |  |
| cooler UA | 29.8 kW/K | zuk |  |
| cooler NTU | 2.08 | ntu |  |
| cooler effectiveness | 0.793 | ntu |  |
| cooler heat | 10.51 MW | ntu |  |
| cooler air out temperature | 521 K | ntu |  |
| cooler helium out temperature | 668 K | ntu |  |
| cooler air pressure drop | 2.43 kPa | eu |  |
| cooler helium tube pressure drop | 39.20 kPa | gni | friction and one velocity head at each end; headers not included |
| cooler helium needed for balanced flow | 2.77 kg/s | ntu | helium flow at which both streams have equal heat capacity |
| cooler header helium speed | 274 m/s | - | at the open end of 24 hot headers, all stages in line |
| throat area | 21,715 mm2 | geometry: layout.py |  |
| air mode chamber pressure | 1.01 MPa | rocket |  |
| air mode chamber temperature | 2,363 K | rocket |  |
| compressor pressure ratio | 2.95 | turbo |  |
| compressor out temperature | 743 K | turbo |  |
| compressor power | 3.02 MW | turbo |  |
| turbine power needed | 3.02 MW | turbo |  |
| turbine out temperature | 853 K | turbo |  |
| turbine pressure ratio | 1.37 | turbo |  |
| circulator power | 1.93 MW | turbo |  |
| circulator in temperature | 268 K | turbo |  |
| heater heat air mode | 8.79 MW | turbo |  |
| heat to hydrogen air mode | 18.21 MW | turbo |  |
| hydrogen flow air mode | 1.68 kg/s | turbo |  |
| fuel to stoichiometric ratio | 2.25 | turbo |  |
| loop heat balance error | -0 | turbo | heat and work in minus out; zero by construction |
| specific impulse note air | - | - | no air-breathing thrust is claimed: intake drag and nozzle flow are not calculated |
| main shaft speed | 19,374 rpm | turbo | from the assumed tip speed and the built tip radius |
| compressor tip speed | 380 m/s | turbo |  |
| compressor inlet axial speed | 65.8 m/s | isen |  |
| compressor flow coefficient | 0.173 | turbo | axial speed / tip speed; 0.4-0.7 is usual for a first stage |
| compressor stage loading | 0.271 | turbo | 6 stages in src/core.py; below about 0.45 is usual |
| turbine stage loading | 7.15 | turbo | two stages, mean blade radius 92.5 mm read from src/core.py turbine(); 1-2 is usual, about 2.5 the practical limit |
| circulator pod volume | 18.7 litre | geometry: layout.py | largest pod, everything included |
| air pipe mach | 0.429 | isen | 6 x bore 50 mm, 12.87 kg/s of air at 1.12 MPa, 743 K |
| chamber air branch mach | 0.339 | isen | 12 x bore 39 mm, 12.87 kg/s of air at 1.12 MPa, 743 K |
| helium hot pipe mach | 0.154 | isen | 1 x bore 70 mm, 6.00 kg/s of helium at 9.40 MPa, 668 K |
| helium turbine pipe mach | 0.185 | isen | 1 x bore 70 mm, 6.00 kg/s of helium at 9.40 MPa, 950 K |
| helium turbine exit mach | 0.243 | isen | 1 x bore 70 mm, 6.00 kg/s of helium at 6.88 MPa, 853 K |
| rocket chamber temperature | 3,435 K | rocket |  |
| rocket characteristic velocity | 2,299 m/s | rocket |  |
| rocket mass flow | 37.8 kg/s | rocket |  |
| rocket hydrogen flow | 5.4 kg/s | rocket |  |
| rocket oxygen flow | 32.4 kg/s | rocket |  |
| bell area ratio | 4 | geometry: layout.py |  |
| bell exit mach | 2.49 | rocket |  |
| bell exit pressure | 0.19 MPa | rocket |  |
| vacuum thrust bells only | 139 kN | rocket | lower bound: twelve bells at 10 deg, nothing gained on the plug |
| vacuum isp bells only | 375 s | rocket | lower bound |
| plug area ratio | 18.9 | plug | circle through the outer lips (r 362 mm) over throat area |
| vacuum thrust ideal plug | 161 kN | rocket | upper bound: perfect expansion to the plug area ratio, no losses at all |
| vacuum isp ideal plug | 435 s | rocket | upper bound; losses not included |
| plug exit mach ideal | 3.56 | plug |  |
| plug turning angle needed | 29.5 deg | plug | angle between bell and axis for ideal full expansion; built: 10 deg |
| hydrogen pump power | 1.06 MW | turbo |  |
| oxygen pump power | 0.27 MW | turbo |  |
| hydrogen temperature needed for pump turbines | 477 K | turbo | so that half the hydrogen can drive both pumps |
| heat to hydrogen rocket mode | 34.50 MW | turbo |  |
| heater oxygen flow rocket mode | 3.64 kg/s | rocket | burned with part of the hydrogen; water vapour as ideal gas |
| hot gas flow | 6.33 kg/s | rocket |  |
| hot gas molar mass | 4.73 kg/kmol | rocket |  |
| hot gas pipe mach | 0.501 | isen | 1 x bore 64 mm, 6.33 kg/s of hot gas at 4.90 MPa, 900 K |
| fuel ring mach | 0.231 | isen | 1 x bore 63 mm, 3.17 kg/s of hot gas at 4.90 MPa, 900 K |
| chamber gas branch mach | 0.294 | isen | 12 x bore 23 mm, 6.33 kg/s of hot gas at 4.90 MPa, 900 K |
| exchanger outlet mach | 0.344 | isen | 1 x bore 52 mm, 5.40 kg/s of hydrogen at 9.40 MPa, 477 K |
| pump turbine inlet mach | 0.201 | isen | 1 x bore 34 mm, 1.35 kg/s of hydrogen at 9.00 MPa, 477 K |
| heater hydrogen inlet mach | 0.311 | isen | 1 x bore 48 mm, 2.70 kg/s of hydrogen at 5.80 MPa, 443 K |
| cooling ring inlet mach | 0.38 | isen | 1 x bore 36 mm, 2.70 kg/s of hydrogen at 9.00 MPa, 477 K |
| cooling ring mach | 0.305 | isen | 1 x bore 28 mm, 1.35 kg/s of hydrogen at 9.00 MPa, 477 K |
| hydrogen pump inlet speed | 16.8 m/s | isen | 1 x bore 76 mm |
| hydrogen pump outlet speed | 59.7 m/s | isen | 1 x bore 40 mm |
| oxygen pump inlet speed | 6.96 m/s | isen | 1 x bore 76 mm |
| oxygen pump outlet speed | 27.8 m/s | isen | 1 x bore 38 mm |
| oxygen heater branch speed | 15.8 m/s | isen | 1 x bore 16 mm |
| oxygen injector post speed | 17.3 m/s | isen | 432 x bore 2.2 mm |
| hydrogen wheel tip speed needed | 353 m/s | turbo | two wheels in line of radius 54 mm (built) |
| oxygen wheel tip speed needed | 103 m/s | turbo | one wheel of radius 56 mm (built) |
| hydrogen pump speed needed | 62,409 rpm | turbo | speed at which the built wheel gives the pressure |
| hydrogen pump speed | 62,400 rpm | turbo | RPM in src/pumps.py |
| hydrogen pump pressure rise at speed | 9.70 MPa | turbo |  |
| oxygen pump speed needed | 17,620 rpm | turbo | speed at which the built wheel gives the pressure |
| oxygen pump speed | 17,620 rpm | turbo | no RPM constant in src/pumps.py: needed speed used |
| oxygen pump pressure rise at speed | 6.70 MPa | turbo |  |
| exchanger tubes each | 481 | geometry: src/heat.py |  |
| exchanger area each | 2.28 m2 | geometry: src/heat.py |  |
| exchangers UA built air | 60.7 kW/K | gni | both exchangers; helium side as a tube bank with an assumed 35 % open area |
| exchangers UA needed air | 146.7 kW/K | ntu | mean temperature difference 124 K |
| exchangers UA built rocket | 86.1 kW/K | gni | both exchangers; helium side as a tube bank with an assumed 35 % open area |
| exchangers UA needed rocket | 138.0 kW/K | ntu | mean temperature difference 250 K (assumed) |
| bypass fuel pipe mach | 0.23 | isen | 1 x bore 12 mm, 0.14 kg/s of hydrogen at 8.50 MPa, 793 K |
| stress cooler casing | 51.59 MPa | stress | cooler casing: 0.38 MPa, bore radius 540 mm, wall 4 mm; Ti-6Al-4V, warm, yield about 550 MPa (memory value), margin factor 10.7 |
| stress air ring | 13.20 MPa | stress | air ring: 1.12 MPa, bore radius 29.5 mm, wall 2.5 mm; Inconel 718 at 650 C, yield about 896 MPa , margin factor 67.9 |
| stress oxygen ring | 65.80 MPa | stress | oxygen ring: 7.00 MPa, bore radius 23.5 mm, wall 2.5 mm; Inconel 718, cold, yield about 1000 MPa (memory value), margin factor 15.2 |
| stress fuel ring | 61.74 MPa | stress | fuel ring: 4.90 MPa, bore radius 31.5 mm, wall 2.5 mm; Inconel 718 at 650 C, yield about 896 MPa (gas is hotter), margin factor 14.5 |
| stress hot helium pipe | 116.67 MPa | stress | hot helium pipe: 10.00 MPa, bore radius 35 mm, wall 3 mm; Inconel 625 at 950 K, yield about 300 MPa (memory value; creep not checked), margin factor 2.6 |
| stress hydrogen pump pipe | 66.67 MPa | stress | hydrogen pump outlet pipe: 10.00 MPa, bore radius 20 mm, wall 3 mm; Inconel 625, cold, yield about 400 MPa (memory value), margin factor 6.0 |
| stress cooler tube | 23.33 MPa | stress | cooler tube: 10.00 MPa, bore radius 0.7 mm, wall 0.3 mm; Inconel 625 at 1100 K, yield about 250 MPa (memory value; creep not checked), margin factor 10.7 |
| stress chamber jacket | 161.64 MPa | stress | chamber jacket (carries chamber and coolant pressure): 9.00 MPa, bore radius 44.9 mm, wall 2.5 mm; Inconel 718, cold side, yield about 1000 MPa (memory value), margin factor 6.2 |
| strut load | 13 kN | stress | upper-bound thrust shared by 12 struts |
| strut buckling load | 53 kN | stress | length 743 mm, pinned; built tube: outside 36.0 mm, mean wall 3.0 mm, Carbon fibre composite, E 70 GPa (memory value, laminate dependent) |
| strut buckling factor | 3.95 | stress |  |
| strut stress | 43.52 MPa | stress |  |

## Shaft speeds

- main shaft: 19,374 rpm
- hydrogen pump: 62,400 rpm
- oxygen pump: 17,620 rpm

## Sources

- **atm**: U.S. Standard Atmosphere 1976, 20-32 km layer: 216.65 K at 20 km rising 1 K/km of geopotential height (layer values confirmed in search extracts of ITU-R P.835 and Wikipedia 'Barometric formula'); pressure from the hydrostatic equation.
- **tm**: Taylor & Maccoll 1933, conical shock flow; solution procedure (guess the shock angle, integrate to the cone) as described on NASA Glenn's 'Supersonic Cone Flow' page (search extract; page could not be opened).
- **isen**: Compressible mass flow function, NASA Glenn 'Mass Flow Choking' page: mdot = A pt/sqrt(Tt) sqrt(g/R) M [1+(g-1)/2 M^2]^-((g+1)/(2(g-1))) (formula seen in search extract).
- **rec**: MIL-E-5008B inlet recovery 1-0.075(M-1)^1.35, NASA Glenn inlet page (formula seen in search extract). Used only as an upper bound.
- **zuk**: Zukauskas 1972 tube-bank correlation, coefficients as in Incropera, Table 7.5/7.6 (numbering depends on edition): staggered, Re 1e3-2e5: C=0.35(ST/SL)^0.2, m=0.60, Pr^0.36. Below Re 1000: single cylinder, C=0.51, m=0.50 (C and m seen in search extracts except the last pair, which is from memory).
- **eu**: Euler-number fit for a staggered bank with pitch ratio 2 (Zukauskas & Ulinskas, as tabulated on Thermopedia 'Tube Banks, Crossflow over'). COEFFICIENTS FROM MEMORY: the page exists but could not be opened. Treat the pressure drop as +-50 %.
- **gni**: Gnielinski: Nu=(f/8)(Re-1000)Pr/(1+12.7 sqrt(f/8)(Pr^(2/3)-1)), f=(0.79 ln Re-1.64)^-2, valid 3000<Re<5e6 (seen in search extracts: BYU ME340 table 8.5, Waterloo ME353). Laminar below Re 2300: Nu=3.66 (textbook value).
- **ntu**: Effectiveness-NTU, counterflow: e=(1-exp(-NTU(1-Cr)))/(1-Cr exp(-NTU(1-Cr))), Kays & London / Incropera (formula seen in search extract). The cooler is multi-pass cross-counterflow, so this is slightly optimistic.
- **turbo**: Steady-flow energy equation with isentropic efficiency (any thermodynamics text). Pump: dp = psi rho U^2 per stage (head coefficient as in MIT OCW 16.512 lecture 26, search extract).
- **rocket**: Ideal rocket relations (Sutton & Biblarz ch. 3; equation numbers not checked): mdot = pc At/c*, F = mdot ve + (pe-pa)Ae, Isp = F/(mdot g0). Gas state from chemical equilibrium (Cantera, h2o2.yaml), shifting equilibrium in the nozzle; propellant enthalpies of the liquids from CoolProp.
- **plug**: Plug nozzle: Angelino, 'Approximate method for plug nozzle design', AIAA J. 2(10) 1964 (method named in several papers found; original not opened): outer lip turns the jet by the difference of Prandtl-Meyer angles.
- **stress**: Thin-wall hoop stress p r/t (standard; no page opened) and Euler column load pi^2 E I/L^2, pinned ends (confirmed in search extracts: Purdue CE270 ch. 8).
- **mat**: Inconel 718 yield 896 MPa at 650 C: Brinkman & Korth data, University of Waterloo fatigue page (search extract). Other strengths are handbook-type values from memory, not checked.

## Limits

- Steady-state, one-dimensional, single design points; nothing was tested.
- No air-breathing thrust or fuel economy is calculated.
- In rocket mode the helium loop only carries heat from the heater to the hydrogen; with no air to compress the helium turbine must be bypassed or idled, and the geometry shows no bypass for that.
- In air mode the heater still needs some hydrogen and a little oxygen; that oxygen is not in the balance.
- No chamber wall temperature, no plug wall temperature, no creep, fatigue, vibration or thermal stress.
- Web pages could not be opened from this machine; formulas were checked against search-result extracts where marked, otherwise they are textbook knowledge from memory.
- Off-design behaviour (take-off to Mach 5) is not calculated.
