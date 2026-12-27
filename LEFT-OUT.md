# What was left out, and what was changed

This folder was put together from a list of files that may go out, not by deleting from the original. What follows is what stayed behind, by kind.

| Kind | What it was |
|---|---|
| Recordings and conversations | what the agents said and did while they worked, and the orders they were given |
| Logs and the record of decisions | the event log, the decision log and the quotes from them. Where a text rested on such a quote, the quote is gone and a word such as "from the record" stays |
| Work notes | who does what, look-and-feel notes, status notes, the reviews in full. Their engineering content is in `FAULTS.md` |
| Reference photographs and downloaded papers | other people's work. The papers are named in `CREDITS.md` |
| Settings of the team's computer | private paths and the computer's name. `env.sh` and `python-packages.txt` were written new |
| Films, picture scenes, caches, trial builds and older versions | large, and made again by the programs |
| The step lists of the assembly films, and longer notes on how real parts of this kind are made | this copy describes shapes, sizes, pressures and alloys, and stays away from making a real motor. The programs that test in which order the parts of the model fit past each other are here, because the fit test needs them |

## Changes to the files that are here

No size, shape or sum was changed. The programs and tables differ from the team's originals only in this:

- `build.py`: the step that made a decision log out of private recordings is taken out
- `src/common.py`: a private path, a computer name or a word of the team's own work talk taken out
- `src/cooler.py`: a private path, a computer name or a word of the team's own work talk taken out
- `src/thrust.py`: a private path, a computer name or a word of the team's own work talk taken out
- `checks/report.json`: a private path, a computer name or a word of the team's own work talk taken out
- `tools/shot`, the small script that starts Blender, was written new. The team's own held private paths and the queue for its shared computer.
- `src/conditions.py`, `parts/parts.json`: one book in copyright was linked as a complete file. The book is still named; the link is gone.
- `checks/report.json`: the error text of the step that ran out of time is replaced by one sentence that says so.
- `src/layout.py`: one comment now names the right file.
- `src/calcs.py`: it now says so when a package is missing and it hands back saved numbers.
- `parts/parts.json` and `parts/parts.csv`: no field was taken out.
- `numbers.csv` was made from `checks/calcs.json`, with values rounded to five digits.
- The record of decisions is private, so a part table that you rebuild can say less about what else was considered than the one in `parts/`.
