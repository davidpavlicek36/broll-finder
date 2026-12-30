"""Step 4: find 9 candidates per marked sentence and draw a contact sheet.

  python search.py --list    show marked sentences and which still need shot ideas
  python search.py           search and write output/sheets/

Shot ideas live in cache/queries.json:
  {"<id>": {"ideas": ["..."], "keywords": ["on-screen words"], "type": "screen" | "real" | "picture" | "any"}}
"""
import argparse
import hashlib
import json
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (CANDIDATES, MISSING_SEEN, OUTPUT, PICKS, QUERIES, identity, list_media, load_index, load_json,
                    marked_sentences, parse_script, save_json, timecode, wanted_type)

SHEETS = OUTPUT / "sheets"


def font(size):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default(size)


def contact_sheet(cells, out, cols=3, rows=3, width=1456, height=819, number=True):
    """cells: list of (PIL image, label), or None for an empty cell."""
    cw, ch = width // cols, height // rows
    sheet = Image.new("RGB", (width, height), "black")
    d = ImageDraw.Draw(sheet)
    small, big = font(15), font(30)
    for i, cell in enumerate(cells):
        if cell is None:
            continue
        img, label = cell
        x, y = i % cols * cw, i // cols * ch
        img = img.copy()
        img.thumbnail((cw - 4, ch - 4))
        sheet.paste(img, (x + (cw - img.width) // 2, y + (ch - img.height) // 2))
        d.rectangle([x + 2, y + ch - 22, x + 10 + d.textlength(label, small), y + ch - 2], fill="black")
        d.text((x + 6, y + ch - 20), label, fill="white", font=small)
        if number:
            d.rectangle([x + 2, y + 2, x + 34, y + 38], fill="#ffd400")
            d.text((x + 10, y + 4), str(i + 1), fill="black", font=big)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)


def seen_for_missing(sentences):
    """Files already ruled out per [MISSING] sentence. The first time, that is everything here now."""
    seen = load_json(MISSING_SEEN, {})
    now = [identity(p) for p in list_media()]
    for s in sentences:
        if s["status"] == "missing" and s["id"] not in seen:
            seen[s["id"]] = now
    save_json(MISSING_SEEN, seen)
    return seen


def keyword_scores(texts, keywords):
    """Share of keywords visible on screen; rare words count more."""
    if not keywords:
        return np.zeros(len(texts))
    hits = np.array([[bool(re.search(r"(?<!\w)" + re.escape(k.lower()) + r"(?!\w)", t)) for k in keywords]
                     for t in texts], float)
    weight = np.log((len(texts) + 1) / (hits.sum(0) + 1)) + 0.1
    return hits @ weight / weight.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo sentences that have not changed")
    args = ap.parse_args()

    blocks, warnings = parse_script()
    marked = marked_sentences(blocks)
    queries, picks = load_json(QUERIES, {}), load_json(PICKS, {})
    seen = seen_for_missing(marked)
    index = load_index()
    for w in warnings:
        print("! " + w)
    for s in marked:
        new = [m for m in index if s["status"] == "broll" or m["identity"] not in seen[s["id"]]]
        s["pool"] = {m["identity"] for m in new}
        state = "NEEDS SHOT IDEAS" if s["id"] not in queries else "needs pick" if s["id"] not in picks else "done"
        if s["status"] == "missing" and not new:
            state += ", no new footage"
        print(f"{s['number']:>2} {s['id']} [{'all' if s['auto'] else s['status']}] {s['text']}"
              + (f"  // {s['comment']}" if s["comment"] else "") + f"  ({state})")
    todo = sum(s["id"] not in picks and bool(s["pool"]) for s in marked)
    if marked:
        print(f"{len(marked)} sentences, {sum(s['auto'] for s in marked)} of them through [ALL]. {todo} still to pick, "
              f"roughly {todo * 3.5:.0f}k tokens of images")
    if not marked:
        print("No marked sentences in script.md")
    if args.list or not marked:
        return
    if not index:
        return print("Nothing indexed yet: run index.py")

    stills = [{**st, "video": m, "type": m["type"]} for m in index for st in m["stills"]]
    emb = np.concatenate([np.load(m["dir"] / "emb.npy") for m in index if m["stills"]])
    texts = [st.get("text", "").lower() for st in stills]
    types = np.array([st["type"] for st in stills])
    owner = np.array([st["video"]["identity"] for st in stills])
    motion = np.zeros(len(stills))
    for k in ("screen", "real"):
        idx = np.flatnonzero(types == k)
        if len(idx):
            order = np.argsort(np.argsort([stills[i]["motion"] for i in idx]))
            motion[idx] = order / max(1, len(idx) - 1)

    results = load_json(CANDIDATES, {})
    version = hashlib.sha1("".join(m["dir"].name for m in index).encode()).hexdigest()
    embedder = None
    print()
    for s in marked:
        q = queries.get(s["id"])
        if not q or not s["pool"]:
            continue
        stamp = hashlib.sha1(json.dumps([q, s["comment"], version, sorted(s["pool"])]).encode()).hexdigest()
        sheet = SHEETS / f"{s['id']}.jpg"  # no number: it changes when sentences are added
        old = results.get(s["id"])
        if old and old["stamp"] == stamp and not args.force and sheet.exists():
            print(f"{s['number']:>2} unchanged  {sheet}")
            continue
        kind = wanted_type(s["comment"]) or q.get("type", "any")
        ok = np.isin(owner, list(s["pool"]))
        if kind != "any":
            ok &= types == kind
        if not ok.any():
            results[s["id"]] = {"stamp": stamp, "candidates": []}
            print(f"{s['number']:>2} no {kind} footage to search")
            continue

        if embedder is None:
            from index import Embedder
            embedder = Embedder()
        sims = emb @ embedder.texts([f"This is a photo of {i}." for i in q["ideas"]]).T
        image = np.zeros(len(stills))
        for k in ("screen", "real", "picture"):  # compare like with like, if there is enough of it
            idx = np.flatnonzero(types == k)
            if len(idx):
                base = sims[idx] if len(idx) >= 20 else sims
                z = (sims[idx] - base.mean(0)) / np.maximum(base.std(0), 0.01)
                image[idx] = 0.7 * z.max(1) + 0.3 * z.mean(1)
        words = keyword_scores(texts, q.get("keywords", []))
        total = image + 2.0 * words
        if re.search(r"\b(fast|quick|rapid|movement|moving|motion|busy)", s["comment"].lower()):
            total += 1.0 * motion

        chosen = []
        for i in np.argsort(-total):
            if len(chosen) == 9:
                break
            if not ok[i]:
                continue
            near = any(owner[i] == owner[j] and abs(stills[i]["t"] - stills[j]["t"]) < 6 for j in chosen)
            alike = any(emb[i] @ emb[j] > (0.985 if types[i] == "screen" else 0.95) for j in chosen)
            if not near and not alike:
                chosen.append(int(i))
        cells, cands = [], []
        for n, i in enumerate(chosen, 1):
            st = stills[i]
            m = st["video"]
            cells.append((Image.open(m["dir"] / st["file"]), f"{m['path'].name[:34]}  " + ("picture" if st["type"] == "picture" else f"{timecode(st['t'])}  {st['type']}")))
            cands.append({"n": n, "identity": m["identity"], "name": m["path"].name, "type": st["type"], "t": st["t"],
                          "segment": st["segment"], "motion": round(float(motion[i]), 2),
                          "similarity": round(float(sims[i].max()), 3), "words": round(float(words[i]), 2),
                          "still": str((m["dir"] / st["file"]).relative_to(OUTPUT.parent))})
        contact_sheet(cells, sheet)
        results[s["id"]] = {"stamp": stamp, "candidates": cands}
        print(f"{s['number']:>2} {sheet}")
        for c in cands:
            where = "picture" if c["type"] == "picture" else (
                f"{c['t']:.1f}s active {c['segment'][0]:.0f}-{c['segment'][1]:.0f}s motion {c['motion']}")
            print(f"     {c['n']} {c['name'][:40]} {where} "
                  f"sim {c['similarity']} words {c['words']}")
    save_json(CANDIDATES, results)


if __name__ == "__main__":
    main()
