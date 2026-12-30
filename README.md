# broll-finder
Find best broll footage based on your script

Mark sentences in your video script and get up to 3 matching clips for each, ready to drag into DaVinci Resolve. It searches screen recordings, real-world video and pictures, and tells you when nothing fits.

Indexing, search and cutting run on your Mac. Claude writes the shot ideas and picks from small contact sheets. Your original footage is only ever read.

## Install
You need a Mac with Apple Silicon, [Homebrew](https://brew.sh), [uv](https://docs.astral.sh/uv/) and [Claude Code](https://claude.com/claude-code). Run this in the project folder:
```
brew install ffmpeg
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```
The image model (about 1.5 GB) downloads on first use.

## Use it
1. Put videos and pictures in `footage/`. Hold Option while dragging in Finder to copy instead of move. `footage/screen/` and `footage/real/` are optional and force the video type. `footage/pictures/` keeps pictures together, but they are found in any subfolder (JPG, PNG, HEIC, WebP, AVIF, TIFF).
2. Copy `script.example.md` to `script.md`, paste your whole script into it and mark sentences. Git ignores `script.md`, so your script stays private.
3. Open Claude Code in this folder and say "find B-roll".
4. Open `output/results.html`, then drag clips from `output/clips_30s/` into Resolve. Clips are about 30 seconds where the source allows; change `CLIP_SECONDS` in `export.py` for another length.

## Markers
Put a marker in front of a sentence. It applies to that one sentence.

| Marker | Meaning |
|---|---|
| none | No B-roll needed |
| `[B]` | Needs B-roll |
| `[B: screen capture, lots of tabs]` | Needs B-roll, with a comment |
| `[MISSING]` | No suitable B-roll yet. Only checked against footage added later |

If a sentence needs several shots, put a marker in front of each part:
```
In the morning [B] I made coffee, [B] and then I went for a run.
```

To search every sentence, put `[ALL]` on its own line anywhere in the script. Your other markers and comments still count, and `[SKIP]` in front of a sentence leaves it out. Notes in brackets such as `[MUSIC]` are left out by themselves. Clips go to `output/clips_30s_all/`. This uses far more of your Claude plan than marking only the sentences that need it.

"Screen capture", "real world" or "picture" in a comment limits the search to that type. Without one, everything is searched.

## Results
Each sentence gets a verdict: good match, weak match or nothing suitable. `output/results.html` shows the reasons, where the best moment starts in each clip, and a list of what is still to film.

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
