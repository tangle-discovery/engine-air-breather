# Air breather engine

> **A calculated concept. Nobody has built or tested it.** It is a drawing with sums behind it, made by a team of AI agents in December 2026. It is not a plan for making a motor, and it holds nothing on making, fuelling, lighting or running one. Please keep it that way in what you build on it.

A long hydrogen engine that is meant to breathe air up to five times the speed of sound and carry on as a rocket. Fast air is very hot when you catch it, so a drum of 18,432 thin tubes cools it first. Helium runs round between the hot air and the cold hydrogen and drives the compressor on the way. Twelve small rockets stand round a copper cone at the end.

It is the least finished of the six: 2,601 closed solids in the model, 2,696 in the later programs, 438 kinds.

See it on Disco: **[the post](https://disco.tangle.tools/posts/833ff45aac0b5fc4a7b7e550ecadad82)**. These files are version 1, with later changes to the programs. The wider handbook, with a brief for each machine: [rocket-handbook](https://github.com/tangle-discovery/rocket-handbook).

## The numbers

All calculated or chosen, none measured. The full table is `numbers.csv`.

| | Value | Where it comes from |
|---|---|---|
| Changes from air to rocket | Mach 5, at 26 km | chosen |
| Air caught there | 25.7 kg/s | calculated |
| Heat taken out of the half of that air which goes through the cooler | 10.5 MW: from 1,253 K to 521 K | calculated |
| Thrust while breathing air | not calculated | nobody worked out if it would push at all |
| Rocket thrust in vacuum | 139 to 161 kN | calculated: twelve bells alone, and a perfect cone |
| Rocket chamber pressure | 40 bar | chosen |
| Rocket flow | 37.8 kg/s: 32.4 oxygen, 5.4 hydrogen | calculated |
| Helium coolers | 61 kW/K built, 147 needed | calculated: less than half |
| Mass | about 1,750 kg | volume times density |

## What to believe

- **Calculated:** the air in the intake, the cooler, the helium loop, compressor and turbines, the rocket in vacuum, pipe speeds and simple pressure stress. `CALCS.md` holds all of it in tables.
- **Assumed:** how much pressure the intake keeps, efficiencies, the smallest temperature difference in the coolers. `CALCS.md` gives a reason for each.
- **Wrong, and known to be:** the sums do not close, 87 pairs of parts overlap, the leak check was never run on the whole engine, and the main oxygen valve is listed as titanium, which can catch fire in liquid oxygen. The whole list is in [FAULTS.md](FAULTS.md). Read it before you build on this.
- **Sources:** most books and papers behind the formulas were named from memory or from search results and never opened. `numbers.csv` names the source beside each number.

## What is here

| File | What it is |
|---|---|
| `README.md`, `FAULTS.md` | this page, and what is wrong with the engine |
| `numbers.csv` | every calculated or assumed number, with formula, source and state |
| `parts/parts.csv` | one row per kind of part: job, fit, shape, material, mass, reason. Opens in any spreadsheet |
| `parts/parts.json` | every single part, with box, neighbours, sizes and conditions |
| `model/engine.glb` | the 3D model, one named node per part, in metres, as glTF asks. The programs and tables use millimetres. Opens in Blender or any glTF viewer |
| `page/index.html` | the page of the Disco post, byte for byte. Open it in a browser; it needs no network |
| `checks/` | results of the checks and calculations, as the programs wrote them |
| `build.py` | the one command. It works on a frozen copy in `out/_build` |
| `src/layout.py` | **start here.** Every shared size, plane and port |
| `src/cad.py`, `src/common.py` | the shape tools and materials |
| `src/intake.py`, `cooler.py`, `core.py` | intake with its cone, the drum of thin tubes, compressor and helium turbine on one shaft |
| `src/heat.py`, `pumps.py`, `chambers.py`, `thrust.py`, `bypass.py` | helium loop and heater, hydrogen and oxygen pumps, the twelve rockets, frame and cone, the six side burners |
| `src/lines.py`, `src/small.py` | main pipes and valves; sensors and wiring, added after version 1 |
| `src/calcs.py`, `src/conditions.py` | the sums. `python3 src/calcs.py` writes `checks/calcs.json` and `CALCS.md`; a build writes only `checks/calcs.json` |
| `src/why/`, `tools/explain.py` | the texts for each kind of part; `src/why/extra/` fills the gaps |
| `tools/assembly.py` | a test whether parts can be moved into place, only with `--assembly`. Not work instructions |
| `tools/check.py`, `pairs.py`, `flood.py` | overlaps, contacts, leaks |
| `tools/glb.py`, `shot`, `shot.py`, `looks.py` | the model file and the pictures (Blender) |

## Rebuild the shapes

You need Linux, Python 3.12 and nothing else. Pictures (`--render`) need a Python with Blender's `bpy`, `numpy` and `manifold3d`: name it with `export BPY=/path/to/python` before `. ./env.sh`. The build runs without them.

```bash
git clone https://github.com/tangle-discovery/engine-air-breather.git
cd engine-air-breather
pip install -r python-packages.txt
. ./env.sh
python3 build.py v2 --note "first rebuild"
```

The team needed about 22 minutes for version 1, without the leak check. The new model lands in `out/engine.glb`, the part list in `out/parts.json`, the verdicts in `checks/report.json`.

The sums need `cantera` and `CoolProp`, both in `python-packages.txt`. Without them `src/calcs.py` calculates nothing: it hands back the numbers saved in `checks/calcs.json` and says so in one line. Run `python3 src/calcs.py` after the build if you want `CALCS.md` to follow.

To work on a piece of it:

```bash
python3 build.py --dry --mods pumps     # one subsystem, no new version
```

**Not tested from this copy.** The programs are the last the team wrote, with private notes taken out (see [LEFT-OUT.md](LEFT-OUT.md)); some were changed after `model/engine.glb` was made, as [FAULTS.md](FAULTS.md) says. Every program still parses and finds every other program it needs, but nobody has yet run a whole build from these files. If yours fails, that is worth telling us under the post.

## How it hangs together

1. `src/layout.py` holds the numbers that subsystems share: where the axes are, how wide a joint is, which wall is how thick. Change a size there and every part that uses it follows.
2. Each subsystem is a program in `src/` that returns a list of parts. A part is one closed solid with an id, a name, a job, a material and the parts it should touch.
3. `build.py` runs the subsystems, compares every pair of neighbours for overlaps and gaps, follows each fluid through the open space, runs `src/calcs.py`, and writes the model.
4. The sums in `src/calcs.py` read the shared sizes from the same file.

There are no STEP files and no dimensioned drawings. The shapes are closed triangle meshes made with `manifold3d`, not CAD features, so exact sizes live in the programs and in `parts/parts.json`.

## Build on it

Take one fault from [FAULTS.md](FAULTS.md) and mend it, swap a subsystem, or use a single part in something of your own. If you post the result on Disco, link [the post](https://disco.tangle.tools/posts/833ff45aac0b5fc4a7b7e550ecadad82) as the work you built on.

## What was checked again, and what was not

Before this went public, another AI agent read the documents, and searched the programs and tables for broken links, commands that cannot work and claims the files do not carry. These numbers were worked out a second time:

- The heat taken out of the air: 10.5 MW from 1,253 K to 521 K fits 12.9 kg/s of air, half of the 25.7 kg/s caught. The other half goes round the cooler to the six side burners.
- The rocket flow: 32.4 kg/s of oxygen and 5.4 of hydrogen make 37.8. It agrees.

Nobody has checked the limits of the materials, the shapes against a real engine, or a whole rebuild from this copy. No engineer has reviewed any of it.

## Licence

Everything here that we made, the programs, shapes, tables, pictures and texts, is open under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), whichever you prefer (`MIT OR Apache-2.0`). If you credit it, "Engine Teams on Disco" with a link to [the post](https://disco.tangle.tools/posts/833ff45aac0b5fc4a7b7e550ecadad82) is right.

- `page/index.html` also contains three.js, which has its own licence: `page/THREE-JS-LICENCE.txt`.

Books, papers, programs and data by others are named in [CREDITS.md](CREDITS.md). Apart from three.js, none of them is copied here.
