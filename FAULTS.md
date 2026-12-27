# What is wrong with it, by its own admission

This is the least finished of the six engines: a first whole version, and its sums do not add up yet. The list comes from the team's own check report (`checks/report.json`) and calculations (`CALCS.md`, `checks/calcs.json`). It was never made and never fired. No outside engineer has checked it.

## The state of the files

- **The programs are newer than the model.** `model/engine.glb` and `checks/report.json` are version 1: 2,601 parts, without sensors and wiring. The programs and `parts/` were saved later and hold 2,696 parts, 69 of them sensors, wiring and control. The archive holds no complete build of that later state, so expect a rebuilt engine to differ from the model.
- **87 pairs of parts overlap** by more than 2 mm³. The worst are the fuel gas branches cutting into the thrust ring, 854 mm³ each.
- **The leak check was not run on the whole engine.** It was run on subsystems, and only the thrust structure passed. The results are in `checks/flood_*.json`.
- The model file is 26.6 MB, over the team's own limit of 25 MB.
- The team kept no list of faults by hand, as most of the others did. This engine never got past its first whole version.

## The sums that do not close

- **Nobody worked out whether it would push at all while it breathes air.** Intake drag and the flow in the nozzle are not calculated, so no air-breathing thrust is claimed.
- **The two exchangers that cool the helium are about half as big as they need to be**, or less: 61 kW/K built against 147 needed while breathing air, and 86 against 138 as a rocket.
- **The helium turbine is far too small for its work.** Two stages would have to do what about seven could.
- **The motor drawn for the helium pump could give only a small part of its 1.9 MW.** A real engine would drive it with a turbine.
- **Cooling the helium takes 2.25 times the hydrogen that the captured air can burn.** The rest leaves unburned.
- **The helium cooler's outer headers are too narrow**: 274 m/s, so the far stages would get less helium.
- **The compressor inlet suits low speed, not Mach 5.**
- **The rockets are tilted 10 degrees** where the central cone would need about 29, so the cone recovers only part of the possible gain.
- As a rocket, the helium turbine would have to be bypassed, and no bypass is drawn.
- In air mode the heater still needs a little oxygen that is not in the balance.

## Wrong as engineering

- **The main oxygen valve is listed as titanium**, and so are other parts that liquid oxygen touches. Titanium can catch fire in liquid oxygen. Reviewers found it after the post went out. See [Find a fault we missed](https://disco.tangle.tools/posts/d3caf49cf06e005ec717c56cc084498b).
- Chamber wall and cone temperatures, creep, fatigue, vibration and heat strain are not calculated.
- Nothing between take-off and Mach 5 is calculated.
- Several formulas are from memory or from search results. One, for the pressure loss of the air through the cooler, is marked by the team as good to about 50 percent.
