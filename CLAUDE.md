# B-roll finder

Finds B-roll for the sentences the user marked in `script.md`. See README.md for markers and commands. Run scripts with `.venv/bin/python`.

## Rules
- Never modify, move or delete anything in `footage/`. Never edit `script.md`, and never choose or invent sentences.
- Never open videos or individual stills. Only view `output/sheets/`, `output/checks/` and `output/skipped.jpg`.
- No paid API calls. Ask before installing anything large.

## Workflow
1. `index.py` (only new files are processed).
2. `search.py --list`. For each sentence that needs shot ideas, add to `cache/queries.json`:
   `"<id>": {"ideas": [3-5 concrete visible things], "keywords": [words likely on screen], "type": "screen|real|picture|any", "film": "what to film if nothing fits"}`
   Follow the comment; otherwise infer from the sentence and the surrounding script. Keep entries of other sentences.
   With `[ALL]` in the script, unmarked sentences are listed as `[all]`. Before the first images, tell the user how many sentences are left and the rough token use from `--list`. Then work in batches of about 10 and save picks after each batch, so a run can stop and resume. Sentences the user marked come first and get first choice of shots. Skip sentences listed as `done`.
3. `search.py`, then view one sheet per sentence. View only sheets that changed.
4. `export.py --check 1:3,7,1 2:4` and view the strips to confirm the action works and find in/out points. Pictures need no check unless details are too small to judge.
5. Write `cache/picks.json` (format in `export.py`). Best first, at most 3, no shot reused. If a search changed the candidates, remove the old entry first.
6. `export.py`, then summarise verdicts and link `output/results.html`.

## Honesty
Search always returns a "best" candidate, even when nothing fits. Judge by the images, not the scores. Fewer than 3 picks is fine. Use `weak` and say what is off, or `none` with a filming suggestion. Don't stretch a match to fill a gap.
