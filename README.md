# broll-finder
Find best broll footage based on your script

Indexing, search and cutting run on your Mac. Claude writes the shot ideas and picks from small contact sheets. Your original footage is only ever read.

## Use it
1. Put videos in `footage/`. Hold Option while dragging in Finder to copy instead of move. `footage/screen/` and `footage/real/` are optional and force the type.
2. Paste your whole script into `script.md` and mark sentences.
3. Open Claude Code in this folder and say "find B-roll".
4. Open `output/results.html`, then drag clips from `output/clips/` into Resolve.

## Markers
Put a marker in front of a sentence. It applies to that one sentence.

| Marker | Meaning |
|---|---|
| none | No B-roll needed |
| `[B]` | Needs B-roll |
| `[B: screen capture, lots of tabs]` | Needs B-roll, with a comment |
| `[MISSING]` | No suitable B-roll yet. Only checked against footage added later |

"Screen capture" or "real world" in a comment limits the search to that type.

## Commands
```
.venv/bin/python index.py --list          files and detected types
.venv/bin/python index.py                 index new footage
.venv/bin/python index.py --show-skipped  see what was filtered out as downtime
.venv/bin/python search.py --list         marked sentences
.venv/bin/python search.py                contact sheets
.venv/bin/python export.py                clips and results page
```
Thresholds are in `SETTINGS` in `common.py`. Changing them re-indexes the footage.

## Install on another Mac
```
brew install ffmpeg
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```
The image model (about 1.5 GB) downloads on first use.
