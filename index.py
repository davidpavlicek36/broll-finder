"""Steps 1-2: find useful moments, save stills, embed them, OCR screen captures.

  python index.py                 index everything new in footage/
  python index.py --minutes 10    test run on a mix of excerpts
  python index.py --list          show files and detected types, index nothing
  python index.py --show-skipped  contact sheet of moments that were filtered out
"""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image

from common import (FOOTAGE, MODEL, OUTPUT, SETTINGS, VIDEOS, detect_type, identity, list_media,
                    is_picture, load_index, load_json, open_picture, probe, save_json, timecode)

FPS = SETTINGS["fps"]


def frame_size(info, width):
    longest = max(info["width"], info["height"])
    k = min(1.0, width / longest)
    return int(info["width"] * k) // 2 * 2, int(info["height"] * k) // 2 * 2


def read_frames(path, info, width, start, length, hardware=True):
    """Yield upright RGB frames, FPS per second. HDR is converted to normal colour."""
    w, h = frame_size(info, width)
    seek = ["-ss", f"{start:.3f}", "-t", f"{length:.3f}"]
    rate = f"fps={FPS}:start_time=0"
    if hardware:
        ten_bit = "10" in info["pix_fmt"]
        vf = (f"{rate},scale_vt=w={w}:h={h}:color_matrix=bt709:color_primaries=bt709:color_transfer=bt709,"
              f"hwdownload,format={'p010le' if ten_bit else 'nv12'},format=rgb24")
        pre = ["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"]
    else:
        vf, pre = f"{rate},scale={w}:{h},format=rgb24", []
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-noautorotate", *pre, *seek, "-i", str(path),
           "-map", f"0:{info['video_index']}", "-vf", vf, "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    count, size = 0, w * h * 3
    try:
        while len(buf := proc.stdout.read(size)) == size:
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            if info["rotation"]:
                frame = np.ascontiguousarray(np.rot90(frame, info["rotation"] // 90))
            count += 1
            yield frame
        err = proc.stderr.read().decode(errors="replace").strip()
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.stderr.close()
    if count == 0:
        if hardware:
            yield from read_frames(path, info, width, start, length, hardware=False)
        else:
            raise RuntimeError(f"could not decode {path.name}: {err[:300]}")
    elif proc.returncode or count < length * FPS * 0.9 - 2:
        print(f"  ! {path.name}: only {count / FPS:.0f}s of {length:.0f}s decoded. {err[:200]}")


def tiles(gray, n=8):
    h, w = gray.shape[0] // n * n, gray.shape[1] // n * n
    return gray[:h, :w].reshape(h // n, n, w // n, n).mean((1, 3))


def sharpness(gray):
    lap = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    return float(lap.var())


def analyse(path, info, kind, start, length, folder):
    """One pass over the video. Saves stills and returns their data plus a per-sample timeline."""
    cfg = SETTINGS[kind]
    screen = kind == "screen"
    drops = {"dark": 0, "blurry": 0, "duplicate": 0}
    stills, kept, change, cuts = [], [], [], []
    prev = ref = None
    last_t = -1e9

    def diff(a, b):
        if screen:  # share of small tiles that changed
            return float((np.abs(a - b) > cfg["tile_diff"]).mean())
        return float(np.abs(a - b).mean())

    for n, frame in enumerate(read_frames(path, info, cfg["width"], start, length)):
        t = n / FPS
        img = Image.fromarray(frame)
        small = img.convert("L").resize((640, max(8, round(640 * img.height / img.width))), Image.BILINEAR)
        gray = np.asarray(small, np.float32)
        sig = tiles(gray, 8 if screen else 16)
        c = diff(sig, prev) if prev is not None else 0.0
        change.append(c)
        is_cut = not screen and c > cfg["cut"]
        if is_cut:
            cuts.append(t)
        prev = sig

        moved = ref is None or is_cut or diff(sig, ref) >= cfg["new_still"]
        calm = c < cfg["active"]
        if not moved or (t - last_t < cfg["gap"] and not is_cut and not (screen and calm)):
            continue
        if np.percentile(gray, 99) < 45:
            drops["dark"] += 1
            continue
        sharp = sharpness(gray)
        if not screen and sharp < cfg["min_sharpness"]:
            drops["blurry"] += 1
            continue
        ref, last_t = sig, t
        if any(diff(sig, k) < cfg["duplicate"] for k in kept):
            drops["duplicate"] += 1
            continue
        kept.append(sig)
        name = f"{len(stills):04d}.jpg"
        img.save(folder / name, quality=85)
        stills.append({"file": name, "t": round(start + t, 2), "sample": n, "sharpness": round(sharp, 1)})

    change = np.array(change, np.float32)
    active = change >= cfg["active"]
    # Bridge pauses up to 1.5 s so one action stays one moment.
    on = np.flatnonzero(active)
    for a, b in zip(on, on[1:]):
        if b - a <= 1.5 * FPS:
            active[a:b] = True
    bounds = np.flatnonzero(np.diff(active.astype(int))) + 1
    edges = sorted({0, len(active), *bounds.tolist(), *(int(c * FPS) for c in cuts)})
    for s in stills:
        n = s.pop("sample")
        i = np.searchsorted(edges, n, side="right")
        s["segment"] = [round(start + edges[i - 1] / FPS, 2), round(start + edges[i] / FPS, 2)]
        s["motion"] = round(float(change[max(0, n - 3):n + 4].mean()), 5)
        s["active"] = bool(active[n])
    return stills, change, active, drops


class Embedder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL, dtype=torch.float32).to(self.device).eval()

    def _run(self, fn, inputs):
        with self.torch.inference_mode():
            out = fn(**inputs.to(self.device))
        out = getattr(out, "pooler_output", out)
        out = out / out.norm(dim=-1, keepdim=True)
        return out.cpu().numpy().astype(np.float32)

    def images(self, paths, batch=16):
        out = []
        for i in range(0, len(paths), batch):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
            out.append(self._run(self.model.get_image_features, self.processor(images=imgs, return_tensors="pt")))
        return np.concatenate(out) if out else np.zeros((0, self.model.config.vision_config.hidden_size), np.float32)

    def texts(self, texts):
        inputs = self.processor(text=[t.lower() for t in texts], padding="max_length",
                                max_length=64, truncation=True, return_tensors="pt")
        return self._run(self.model.get_text_features, inputs)


def ocr(path):
    from ocrmac import ocrmac
    return " ".join(r[0] for r in ocrmac.OCR(str(path), recognition_level="accurate").recognize() if r[1] >= 0.3)


def choose_excerpts(files, minutes, per_file=180.0):
    """Alternate screen and real footage until the time budget is used up. Pictures are always included."""
    queues = {k: [f for f in files if f["type"] == k] for k in ("screen", "real")}
    # Vary the picks, but the same way every time.
    for q in queues.values():
        random.Random(1).shuffle(q)
    left, chosen, used = minutes * 60, [f for f in files if f["type"] == "picture"], {"screen": 0.0, "real": 0.0}
    while left > 5 and any(queues.values()):
        k = min((k for k in queues if queues[k]), key=lambda k: used[k])
        f = queues[k].pop()
        length = min(f["info"]["duration"], per_file, left)
        start = 0.0 if length >= f["info"]["duration"] else (f["info"]["duration"] - length) * 0.3
        f["window"] = [round(start, 2), round(start + length, 2)]
        chosen.append(f)
        used[k] += length
        left -= length
    return chosen


def process(f):
    folder = VIDEOS / (f["key"] + ".partial")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    a, b = f["window"]
    began = time.time()
    if f["type"] == "picture":
        img = open_picture(f["path"])
        f["info"].update(width=img.width, height=img.height)
        img = img.convert("RGBA")
        img.thumbnail((SETTINGS["picture"]["width"],) * 2)
        flat = Image.new("RGB", img.size, "white")
        flat.paste(img, mask=img.getchannel("A"))
        flat.save(folder / "0000.jpg", quality=88)
        still = {"file": "0000.jpg", "t": 0.0, "segment": [0.0, 0.0], "motion": 0.0, "active": False,
                 "text": ocr(folder / "0000.jpg")}
        return folder, [still], np.zeros(0, bool), {}, time.time() - began
    stills, change, active, drops = analyse(f["path"], f["info"], f["type"], a, b - a, folder)
    np.savez_compressed(folder / "timeline.npz", change=change, active=active)
    if f["type"] == "screen":
        for s in stills:
            s["text"] = ocr(folder / s["file"])
    return folder, stills, active, drops, time.time() - began


def show_skipped():
    """Sample moments from the filtered-out time, spread over all videos."""
    from search import contact_sheet
    spots = []
    for m in load_index():
        if m["type"] == "picture":
            continue
        idle = np.flatnonzero(~np.load(m["dir"] / "timeline.npz")["active"])
        spots += [(m, m["window"][0] + n / FPS) for n in idle]
    if not spots:
        return print("Nothing was skipped.")
    picks = [spots[int(i)] for i in np.linspace(0, len(spots) - 1, min(9, len(spots)))]
    cells = []
    for m, t in picks:
        frame = next(read_frames(m["path"], m["info"], 960, t, 1))
        cells.append((Image.fromarray(frame), f"{m['path'].name[:34]}  {timecode(t)}"))
    out = OUTPUT / "skipped.jpg"
    contact_sheet(cells, out)
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, help="only index a mix of excerpts of this total length")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--show-skipped", action="store_true")
    args = ap.parse_args()
    if args.show_skipped:
        return show_skipped()

    began = time.time()
    videos = list_media()
    if not videos:
        return print(f"No videos or pictures in {FOOTAGE}")

    def describe(p):
        try:
            info = {"duration": 0.0} if is_picture(p) else probe(p)
            return {"path": p, "info": info, "type": detect_type(p, info), "identity": identity(p),
                    "window": [0.0, round(info["duration"], 2)]}
        except RuntimeError as e:
            print(f"  ! skipped: {e}")

    with ThreadPoolExecutor(4) as pool:
        files = [f for f in pool.map(describe, videos) if f and (f["type"] == "picture" or f["info"]["duration"] > 0)]
    if args.list:
        for f in files:
            i = f["info"]
            if f["type"] == "picture":
                print(f"picture {f['path'].relative_to(FOOTAGE)}")
                continue
            print(f"{f['type']:6} {timecode(i['duration'])}  {i['width']}x{i['height']} {i['codec']:5} "
                  f"{i['avg_fps']:6.2f} fps  {i['transfer'] or '-':13} {f['path'].relative_to(FOOTAGE)}")
        return print(f"{len(files)} files, {sum(f['info']['duration'] for f in files) / 60:.1f} min")

    if args.minutes:
        files = choose_excerpts(files, args.minutes)
    todo = []
    for f in files:
        stamp = json.dumps([f["identity"], f["type"], f["window"], SETTINGS, MODEL], sort_keys=True)
        f["key"] = hashlib.sha1(stamp.encode()).hexdigest()[:16]
        if not (VIDEOS / f["key"] / "meta.json").exists():
            todo.append(f)
    print(f"{len(files)} files, {len(files) - len(todo)} already indexed, {len(todo)} to do")

    if todo:
        embedder = Embedder()
        # Longest first, three at a time.
        todo.sort(key=lambda f: f["window"][0] - f["window"][1])
        with ThreadPoolExecutor(3) as pool:
            jobs = {pool.submit(process, f): f for f in todo}
            for job in as_completed(jobs):
                f = jobs[job]
                try:
                    folder, stills, active, drops, took = job.result()
                except Exception as e:
                    print(f"  ! failed: {f['path'].name}: {e}")
                    continue
                np.save(folder / "emb.npy", embedder.images([folder / s["file"] for s in stills]))
                save_json(folder / "meta.json", {
                    "identity": f["identity"], "name": f["path"].name, "type": f["type"], "window": f["window"],
                    "info": f["info"], "settings": SETTINGS, "model": MODEL, "stills": stills, "drops": drops,
                    "seconds": len(active) / FPS, "active_seconds": float(active.sum()) / FPS})
                final = VIDEOS / f["key"]
                shutil.rmtree(final, ignore_errors=True)
                folder.rename(final)
                if f["type"] == "picture":
                    continue
                print(f"  {f['path'].name}: {len(stills)} stills from {len(active) / FPS:.0f}s ({took:.0f}s)", flush=True)

    print()
    keys = {f["key"] for f in files}
    metas = [load_json(VIDEOS / k / "meta.json") for k in keys if (VIDEOS / k / "meta.json").exists()]
    for kind in ("screen", "real"):
        ms = [m for m in metas if m["type"] == kind]
        if not ms:
            continue
        total, act = sum(m["seconds"] for m in ms), sum(m["active_seconds"] for m in ms)
        drops = {k: sum(m["drops"][k] for m in ms) for k in ms[0]["drops"]}
        print(f"{kind:6} {len(ms)} videos, {total / 60:.1f} min, {1 - act / max(total, 1):.0%} downtime, "
              f"{sum(len(m['stills']) for m in ms)} stills kept, dropped: {drops}")
    print(f"pictures: {sum(m['type'] == 'picture' for m in metas)}")
    print(f"Took {time.time() - began:.0f}s")


if __name__ == "__main__":
    main()
