"""Steps 5-6: check frames, then clips and the results page.

  python export.py --check 1:3,7,1 2:4,5    strips around candidates 3,7,1 of sentence 1, ...
  python export.py                          cut the picks and write output/results.html

Picks live in cache/picks.json:
  {"<id>": {"verdict": "good" | "weak" | "none", "note": "...", "film": "what to film",
            "picks": [{"candidate": 3, "in": 190.0, "out": 196.0, "reason": "...", "weak": false}]}}
Pictures need no "in" and "out".
"""
import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from PIL import Image

from common import (CACHE, CANDIDATES, MISSING_SEEN, OUTPUT, PICKS, QUERIES, ROOT, identity, list_media,
                    load_index, load_json, marked_sentences, open_picture, parse_script, probe, save_json, timecode)

CLIP_SECONDS = 30  # wanted clip length; shorter if the source is shorter or another pick is close by
HANDLE = 2.0       # extra footage on each side that is always kept
# One folder per length, so clips already used in an edit are never replaced.
CLIPS = OUTPUT / f"clips_{CLIP_SECONDS}s"
MANIFEST = CACHE / f"exported_{CLIP_SECONDS}s.json"
# [ALL] numbers the sentences differently, so it gets its own folder too.
CLIPS_ALL = OUTPUT / f"clips_{CLIP_SECONDS}s_all"
MANIFEST_ALL = CACHE / f"exported_{CLIP_SECONDS}s_all.json"
RATES = [("24000/1001", 23.976), ("24", 24), ("25", 25), ("30000/1001", 29.97), ("30", 30),
         ("50", 50), ("60000/1001", 59.94), ("60", 60), ("100", 100), ("120000/1001", 119.88), ("120", 120)]


def check(specs):
    from index import read_frames
    from search import contact_sheet
    by_number = {s["number"]: s for s in marked_sentences(parse_script()[0])}
    cands = load_json(CANDIDATES, {})
    videos = {m["identity"]: m for m in load_index()}
    for spec in specs:
        number, _, picks = spec.partition(":")
        s = by_number[int(number)]
        jobs = []
        for n in map(int, picks.split(",")):
            c = next(c for c in cands[s["id"]]["candidates"] if c["n"] == n)
            m = videos[c["identity"]]
            if m["type"] == "picture":
                jobs += [(m, None, n)] + [None] * 4
                continue
            end = m["info"]["duration"]
            jobs += [(m, min(max(0, c["t"] + off), max(0, end - 0.6)), n) for off in (-3, -1.5, 0, 1.5, 3)]

        def cell(job):
            if job is None:
                return None
            m, t, n = job
            if t is None:
                return Image.open(m["dir"] / m["stills"][0]["file"]), f"#{n}  picture"
            return Image.fromarray(next(read_frames(m["path"], m["info"], 640, t, 0.6))), f"#{n}  {t:.1f}s"

        with ThreadPoolExecutor(4) as pool:
            cells = list(pool.map(cell, jobs))
        rows = len(jobs) // 5
        out = OUTPUT / "checks" / f"{s['number']:02d}_{s['id']}.jpg"
        contact_sheet(cells, out, cols=5, rows=rows, height=164 * rows, number=False)
        print(out)


def constant_rate(info, kind):
    fps = info["avg_fps"] or info["r_fps"] or 30
    if kind == "screen":  # often variable: round up to a normal rate
        return "60" if fps > 31 else "30"
    return min(RATES, key=lambda r: abs(r[1] - fps))[0]


def cut(job):
    src, info, kind, a, b, dest = job
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-hwaccel", "videotoolbox", "-ss", f"{a:.3f}", "-i", str(src),
           "-t", f"{b - a:.3f}", "-map", f"0:{info['video_index']}"]
    if info["audio_index"] is not None:
        cmd += ["-map", f"0:{info['audio_index']}", "-c:a", "aac", "-b:a", "256k"]
    cmd += ["-r", constant_rate(info, kind), "-fps_mode", "cfr", "-c:v", "hevc_videotoolbox", "-profile:v", "main10",
            "-pix_fmt", "p010le", "-q:v", "70", "-tag:v", "hvc1"]
    for flag, key in (("-color_primaries", "primaries"), ("-color_trc", "transfer"), ("-colorspace", "matrix")):
        if info[key] and info[key] != "unknown":
            cmd += [flag, info[key]]
    tmp = dest.with_name(".partial_" + dest.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([*cmd, "-map_metadata", "-1", str(tmp)], capture_output=True, text=True)
    if r.returncode or not tmp.exists() or abs(probe(tmp)["duration"] - (b - a)) > 0.5:
        tmp.unlink(missing_ok=True)
        return f"{dest.name}: {r.stderr.strip()[:300] or 'unexpected clip length'}"
    tmp.replace(dest)


def export_picture(src, dest):
    """Copy ordinary upright pictures; convert the rest to something Resolve opens."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        img = open_picture(src)
        with Image.open(src) if dest.suffix == src.suffix.lower() else img as original:
            upright = original.getexif().get(0x0112, 1) == 1
        if dest.suffix == src.suffix.lower() and upright:
            shutil.copyfile(src, dest)
        elif dest.suffix == ".png":
            img.save(dest, icc_profile=img.info.get("icc_profile"))
        else:
            img.convert("RGB").save(dest, quality=97, subsampling=0, icc_profile=img.info.get("icc_profile"))
    except (OSError, RuntimeError) as e:
        dest.unlink(missing_ok=True)
        return f"{dest.name}: {e}"


def picture_suffix(path):
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg", ".png"):
        return ext
    return ".jpg" if ext in (".heic", ".heif") else ".png"


def slug(text, words=5):
    return "-".join(re.findall(r"[^\W_]+", text.lower().replace("'", "").replace("’", ""))[:words]) or "sentence"


def resolve(marked, picks, cands, videos):
    """Tie picks to a video and time, so they survive later searches. Returns a list of problems."""
    errors, used = [], []
    for s in marked:
        p = picks.get(s["id"])
        if not p:
            continue
        if p["verdict"] not in ("good", "weak", "none"):
            errors.append(f"{s['number']}: unknown verdict {p['verdict']}")
        if (p["verdict"] == "none") != (not p.get("picks")):
            errors.append(f"{s['number']}: verdict and picks do not agree")
        if len(p.get("picks", [])) > 3:
            errors.append(f"{s['number']}: more than 3 picks")
        for k in p.get("picks", []):
            if "identity" not in k:
                c = next((c for c in cands.get(s["id"], {}).get("candidates", []) if c["n"] == k["candidate"]), None)
                if c is None:
                    errors.append(f"{s['number']}: no candidate {k['candidate']}")
                    continue
                k.update(identity=c["identity"], name=c["name"], t=c["t"], still=c["still"], type=c["type"])
            m = videos.get(k["identity"])
            if m is None:
                errors.append(f"{s['number']}: {k['name']} is no longer in footage/ or not indexed")
                continue
            if m["type"] == "picture":
                k["in"], k["out"] = 0.0, 1.0  # so reuse is caught below
            elif not 0 <= k["in"] < k["out"] <= m["info"]["duration"] + 0.05:
                errors.append(f"{s['number']}: bad in/out for {k['name']}")
            for num, vid, a, b in used:
                if vid == k["identity"] and k["in"] < b and a < k["out"]:
                    where = "" if m["type"] == "picture" else f" {k['in']}-{k['out']}s"
                    errors.append(f"{s['number']}: {k['name']}{where} is already used by sentence {num}")
            used.append((s["number"], k["identity"], k["in"], k["out"]))
    return errors


def clip_range(k, duration, others):
    """Grow a pick to CLIP_SECONDS, sharing the gap with neighbouring picks from the same video."""
    a, b = k["in"], k["out"]
    first = max(0.0, a - HANDLE)
    last = min(duration, b + HANDLE)
    low = min(first, max([0.0] + [(o["out"] + a) / 2 for o in others if o["out"] <= a]))
    high = max(last, min([duration] + [(b + o["in"]) / 2 for o in others if o["in"] >= b]))
    extra = max(0.0, CLIP_SECONDS - (b - a))
    start, end = a - extra / 2, b + extra / 2
    if start < low:
        start, end = low, end + low - start
    if end > high:
        start, end = max(low, start - (end - high)), high
    return round(min(start, first), 3), round(max(end, last), 3)


def reuse(job, spec):
    """Copy a clip that was already cut the same way for the other folder (marked only or [ALL])."""
    for folder, manifest in ((CLIPS, MANIFEST), (CLIPS_ALL, MANIFEST_ALL)):
        for rel, old in load_json(manifest, {}).items():
            if old == spec and rel.endswith(".mov") and (folder / rel).exists():
                job[5].parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / rel, job[5])
                return True
    return False


def export():
    blocks, _ = parse_script()
    marked = marked_sentences(blocks)
    picks, cands = load_json(PICKS, {}), load_json(CANDIDATES, {})
    videos = {m["identity"]: m for m in load_index()}
    errors = resolve(marked, picks, cands, videos)
    if errors:
        sys.exit("Fix cache/picks.json:\n  " + "\n  ".join(errors))
    save_json(PICKS, picks)

    clips, manifest_file = (CLIPS_ALL, MANIFEST_ALL) if any(s["auto"] for s in marked) else (CLIPS, MANIFEST)
    old, manifest, jobs = load_json(manifest_file, {}), {}, []
    all_picks = [k for s in marked for k in picks.get(s["id"], {}).get("picks", [])]
    for s in marked:
        for rank, k in enumerate(picks.get(s["id"], {}).get("picks", []), 1):
            m = videos[k["identity"]]
            picture = m["type"] == "picture"
            a, b = (0, 0) if picture else clip_range(
                k, m["info"]["duration"], [o for o in all_picks if o is not k and o["identity"] == k["identity"]])
            k["starts_at"] = round(k["in"] - a, 1)
            stem = re.sub(r"[^\w-]+", "_", m["path"].stem)[:40]
            num = s["label"]
            rel = f"{num}_{slug(s['text'])}/{num}_{rank}_{stem}" + (
                picture_suffix(m["path"]) if picture else f"_{timecode(k['in'], '-')}.mov")
            k["clip"] = rel
            manifest[rel] = [k["identity"], a, b]
            if old.get(rel) != manifest[rel] or not (clips / rel).exists():
                job = (m["path"], m["info"], m["type"], a, b, clips / rel)
                if not reuse(job, manifest[rel]):
                    jobs.append(job)
    # Remove only clips this script made earlier and no longer needs.
    for rel in set(old) - set(manifest):
        (clips / rel).unlink(missing_ok=True)
        try:
            (clips / rel).parent.rmdir()
        except OSError:
            pass
    with ThreadPoolExecutor(2) as pool:
        failed = [e for e in pool.map(lambda j: export_picture(j[0], j[5]) if j[2] == "picture" else cut(j), jobs) if e]
    for rel in list(manifest):
        if not (clips / rel).exists():
            del manifest[rel]
    save_json(manifest_file, manifest)

    # These [MISSING] sentences have now been checked against the current footage.
    seen = load_json(MISSING_SEEN, {})
    for s in marked:
        if s["status"] == "missing" and s["id"] in picks:
            seen[s["id"]] = sorted({*seen.get(s["id"], []), *(identity(p) for p in list_media() if identity(p) in videos)})
    save_json(MISSING_SEEN, seen)

    write_page(blocks, picks, load_json(QUERIES, {}), clips)
    print(f"{len(jobs) - len(failed)} clips and pictures exported, {len(manifest)} in total\n{clips}\n{OUTPUT / 'results.html'}")
    if failed:
        sys.exit("Failed:\n  " + "\n  ".join(failed))


LABEL = {"good": "Good match", "weak": "Weak match", "none": "Nothing suitable", "missing": "Still to film", "todo": "Not searched yet"}
CSS = """
:root{color-scheme:light dark;--bg:#fbfaf8;--fg:#22211f;--dim:#6c6963;--line:#dedad3;--good:#237a48;--weak:#9a6200;--none:#b3372b;--todo:#6c6963}
@media(prefers-color-scheme:dark){:root{--bg:#191817;--fg:#eceae6;--dim:#a29e96;--line:#383633;--good:#6cc991;--weak:#e2ad55;--none:#f08a7d;--todo:#a29e96}}
*{box-sizing:border-box}body{margin:0 auto;padding:40px 24px 80px;max-width:1080px;background:var(--bg);color:var(--fg);font:16px/1.6 -apple-system,sans-serif}
h1{font-size:26px}h2{font-size:20px;margin:48px 0 12px}h3{font-size:18px;line-height:1.4;margin:4px 0 8px;max-width:44em}
.script{max-width:44em}.script h4{margin:22px 0 4px}.script a{color:inherit;text-decoration:underline 2px;text-underline-offset:4px}
.good{--c:var(--good)}.weak{--c:var(--weak)}.none,.missing{--c:var(--none)}.todo{--c:var(--todo)}
.script a{text-decoration-color:var(--c)}.verdict{color:var(--c);font-weight:600}
section{border-top:1px solid var(--line);padding:24px 0}p{margin:6px 0;max-width:48em}.dim{color:var(--dim);font-size:14px}
.shots{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:20px;margin-top:16px}.shots>div{max-width:480px;min-width:0}
video,img{width:100%;aspect-ratio:16/9;background:#000;display:block;object-fit:contain}.file{overflow-wrap:anywhere}
"""


def write_page(blocks, picks, queries, clips):
    e = html.escape

    def state(s):
        p = picks.get(s["id"])
        if p and p["verdict"] != "none":
            return p["verdict"]
        return "missing" if s["status"] == "missing" else (p["verdict"] if p else "todo")

    script, body, film = [], [], []
    for b in blocks:
        if "heading" in b:
            script.append(f"<h4>{e(b['heading'])}</h4>")
            continue
        script.append("<p>" + " ".join(
            f'<a class="{state(s)}" href="#s{s["number"]}">{e(s["text"])}</a>' if s["status"] else e(s["text"])
            for s in b["sentences"]) + "</p>")
        for s in b["sentences"]:
            if not s["status"]:
                continue
            p, st = picks.get(s["id"], {}), state(s)
            q = queries.get(s["id"], {})
            out = [f'<section id="s{s["number"]}"><span class="verdict {st}">{s["number"]}. {LABEL[st]}</span><h3>{e(s["text"])}</h3>']
            if s["comment"]:
                out.append(f'<p class="dim">Your comment: {e(s["comment"])}</p>')
            if p.get("note"):
                out.append(f"<p>{e(p['note'])}</p>")
            if q.get("ideas"):
                words = f". On-screen words: {e(', '.join(q['keywords']))}" if q.get("keywords") else ""
                out.append(f'<p class="dim">Searched for: {e("; ".join(q["ideas"]))}{words}</p>')
            if st in ("none", "missing"):
                tip = p.get("film") or q.get("film") or ""
                if not s["auto"]:  # only sentences the user marked are a filming to-do
                    film.append(f'<li><a href="#s{s["number"]}">{e(s["text"])}</a>{" " + e(tip) if tip else ""}</li>')
                if tip:
                    out.append(f"<p>To film: {e(tip)}</p>")
            out.append('<div class="shots">')
            for rank, k in enumerate(p.get("picks", []), 1):
                poster = quote(os.path.relpath(ROOT / k["still"], OUTPUT))
                weak = ' <span class="verdict weak">Weak</span>' if k.get("weak") or st == "weak" else ""
                media, when = (f'<img loading="lazy" alt="" src="{poster}">', "Picture") if k["type"] == "picture" else (
                    f'<video controls muted preload="none" poster="{poster}" src="{clips.name}/{quote(k["clip"])}#t={k["starts_at"]}"></video>',
                    f'{timecode(k["in"])} to {timecode(k["out"])} in the source<br>Best moment starts {k["starts_at"]:.0f} s into the clip')
                out.append(f'<div>{media}'
                           f'<p><b>{rank}.</b> {e(k["reason"])}{weak}</p><p class="dim file">{e(k["name"])}<br>'
                           f'{when}</p></div>')
            out.append("</div></section>")
            body.append("".join(out))
    page = (f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>B-roll results</title><style>{CSS}</style><h1>B-roll results</h1><div class="script">{"".join(script)}</div>'
            + (f'<h2>Still to film</h2><ul>{"".join(film)}</ul>' if film else "")
            + f'<h2>Shots</h2>{"".join(body)}</html>')
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "results.html").write_text(page)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", nargs="+", metavar="N:a,b,c")
    args = ap.parse_args()
    check(args.check) if args.check else export()
