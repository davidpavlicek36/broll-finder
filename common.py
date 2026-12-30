"""Shared paths, settings, script parser and small helpers."""
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOOTAGE = ROOT / "footage"
SCRIPT = ROOT / "script.md"
CACHE = ROOT / "cache"
VIDEOS = CACHE / "videos"
OUTPUT = ROOT / "output"
QUERIES = CACHE / "queries.json"
CANDIDATES = CACHE / "candidates.json"
PICKS = CACHE / "picks.json"
MISSING_SEEN = CACHE / "missing_seen.json"

MODEL = "google/siglip2-base-patch16-384"
EXTENSIONS = {".mp4", ".mov", ".mkv", ".m4v", ".mts", ".m2ts", ".webm", ".avi"}
PICTURES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".avif", ".tif", ".tiff"}

# Changing anything in here re-indexes the footage.
SETTINGS = {
    "version": 1,
    "fps": 2,               # samples per second
    "screen": {
        "width": 1920,      # still size; large enough for OCR
        "tile_diff": 6,     # brightness change (0-255) for a tile to count as changed
        "active": 0.004,    # share of changed tiles between samples = something happens
        "new_still": 0.012, # share of changed tiles since the last still = new still
        "duplicate": 0.004, # below this an earlier still already shows the same screen
        "gap": 2.0,         # minimum seconds between stills while things are moving
    },
    "real": {
        "width": 960,
        "active": 2.5,      # mean brightness change between samples
        "new_still": 9.0,
        "duplicate": 4.0,
        "cut": 38.0,
        "gap": 3.0,
        "min_sharpness": 12.0,
    },
    "picture": {"width": 1920},
}


def load_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def timecode(seconds, sep=":"):
    s = int(seconds)
    return f"{s // 3600:02d}{sep}{s % 3600 // 60:02d}{sep}{s % 60:02d}"


# --- script.md -------------------------------------------------------------

ALL = re.compile(r"\[\s*ALL\s*\]", re.I)  # anywhere in the script: search unmarked sentences too
MARKER = re.compile(r"\[\s*(B|MISSING|SKIP)\s*(?::\s*([^\]]*))?\]", re.I)
SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]*_]*(?=\s|$)")
ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|mr|mrs|ms|dr|vs|approx)|\b[A-Z])\.$", re.I)


def split_sentences(text):
    out, start = [], 0
    for m in SENTENCE_END.finditer(text):
        piece = text[start:m.end()]
        tail = piece.rstrip()
        if re.match(r"\s+[a-z]", text[m.end():]):  # "well... maybe" is one sentence
            continue
        if ABBREVIATION.search(tail) and not re.search(r"\bI\.$", tail) and m.end() < len(text.rstrip()):
            continue
        out.append(piece.strip())
        start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def parse_script(text=None):
    """Return (blocks, warnings). A block is a heading or a list of sentences."""
    if text is None:
        text = SCRIPT.read_text() if SCRIPT.exists() else ""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = text.replace("\\[", "[").replace("\\]", "]").replace("\u2028", "\n")

    text, search_all = ALL.subn("", text)

    raw, para = [], []

    def flush():
        if para:
            raw.append(("text", " ".join(para)))
            para.clear()

    for line in text.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"[-*_]{3,}", line):
            flush()
        elif re.match(r"#{1,6}\s", line):
            flush()
            raw.append(("heading", line.lstrip("#").strip()))
        else:
            item = re.match(r"(?:[-*+]|\d+[.)])\s+(.*)", line)
            if item:
                flush()
                line = item.group(1)
            # A line break ends the paragraph unless it clearly falls inside a sentence.
            elif para and (re.search(r"[.!?…:\]][\"'”’)*_]*$", para[-1])
                           or not (line[0].islower() or 50 <= len(para[-1]) <= 120)):
                if not re.fullmatch(MARKER, para[-1]):
                    flush()
            para.append(line)
    flush()

    blocks, warnings = [], []
    for kind, content in raw:
        if kind == "heading":
            blocks.append({"heading": content})
            continue
        sentences, pos, marker = [], 0, None
        for m in [*MARKER.finditer(content), None]:
            chunk = split_sentences(content[pos:m.start() if m else len(content)])
            if marker and not chunk:
                warnings.append(f"Marker {marker.group(0)} has no sentence after it")
            for i, s in enumerate(chunk):
                item = {"text": s, "status": None, "comment": "", "auto": False}
                if marker and i == 0:
                    item["status"] = {"B": "broll", "MISSING": "missing", "SKIP": None}[marker.group(1).upper()]
                    item["comment"] = (marker.group(2) or "").strip()
                elif search_all:
                    # Leave out [notes] and the words leading up to a marker inside a sentence.
                    note = re.fullmatch(r"\[[^\]]*\][.!?]*", s)
                    lead_in = m and i == len(chunk) - 1 and not SENTENCE_END.search(s)
                    if not note and not lead_in and re.search(r"\w", s):
                        item.update(status="broll", auto=True)
                sentences.append(item)
            if m:
                pos, marker = m.end(), m
        blocks.append({"sentences": sentences})
    # Marked sentences get their ids first, so switching [ALL] on or off never changes them.
    marked, seen = marked_sentences(blocks), {}
    for s in sorted(marked, key=lambda s: s["auto"]):
        h = hashlib.sha1(re.sub(r"\W+", " ", s["text"].lower()).strip().encode()).hexdigest()[:8]
        seen[h] = seen.get(h, 0) + 1
        s["id"] = h if seen[h] == 1 else f"{h}-{seen[h]}"
    for n, s in enumerate(marked, 1):
        s["number"] = n
        s["label"] = str(n).zfill(max(2, len(str(len(marked)))))
    # Other [notes] are fine; only point out likely typos.
    for stray in re.findall(r"\[\s*(?:b[\s-]*roll|b\s|mis+\w*g)[^\]\n]*\]", MARKER.sub("", text), re.I):
        warnings.append(f"Looks like a marker but is not one: {stray}")
    return blocks, warnings


def marked_sentences(blocks):
    return [s for b in blocks for s in b.get("sentences", []) if s["status"]]


def wanted_type(comment):
    """'screen', 'real' or 'picture' if the comment asks for it, else None."""
    c = comment.lower()
    if re.search(r"screen[\s-]*(cap|rec|cast|shot|grab)", c):
        return "screen"
    if re.search(r"real[\s-]*(world|life|video|footage)", c):
        return "real"
    if re.search(r"\b(picture|photo|still image|image)s?\b", c):
        return "picture"
    return None


# --- video and picture files -----------------------------------------------------------

def is_picture(path):
    return path.suffix.lower() in PICTURES


def open_picture(path):
    """Upright picture. macOS decodes the formats Pillow can't, such as iPhone HEIC."""
    from PIL import Image, ImageOps
    try:
        img = Image.open(path)
        img.load()
    except OSError:
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "picture.png"
            r = subprocess.run(["sips", "-s", "format", "png", str(path), "--out", str(png)], capture_output=True, text=True)
            if r.returncode or not png.exists():
                raise RuntimeError(f"could not open {path.name}")
            img = Image.open(png)
            img.load()
    return ImageOps.exif_transpose(img)


def list_media():
    found = []
    for folder, dirs, files in os.walk(FOOTAGE, followlinks=True):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            if not f.startswith(".") and Path(f).suffix.lower() in EXTENSIONS | PICTURES:
                found.append(Path(folder) / f)
    return sorted(found)


def identity(path):
    st = path.stat()
    return hashlib.sha1(f"{path.name}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]


def probe(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-of", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffprobe failed on {path.name}: {r.stderr.strip()[:300]}")
    data = json.loads(r.stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    if v is None:
        raise RuntimeError(f"{path.name} has no video stream")
    # The first ordinary audio track; iPhones add a second one ffmpeg can't decode.
    audio = next((s["index"] for s in data["streams"] if s["codec_type"] == "audio"
                  and (s.get("codec_name") == "aac" or s.get("codec_name", "").startswith("pcm"))), None)

    def rate(key):
        a, _, b = v.get(key, "0/1").partition("/")
        return float(a) / float(b or 1) if float(b or 1) else 0.0

    rotation = next((int(d["rotation"]) for d in v.get("side_data_list", []) if "rotation" in d), 0)
    tags = {k.lower(): str(x) for k, x in {**data["format"].get("tags", {}), **v.get("tags", {})}.items()}
    return {
        "duration": float(v.get("duration") or data["format"].get("duration") or 0),
        "width": v["width"], "height": v["height"], "rotation": rotation % 360,
        "codec": v["codec_name"], "pix_fmt": v.get("pix_fmt", ""),
        "transfer": v.get("color_transfer", ""), "primaries": v.get("color_primaries", ""),
        "matrix": v.get("color_space", ""),
        "avg_fps": rate("avg_frame_rate"), "r_fps": rate("r_frame_rate"),
        "video_index": v["index"], "audio_index": audio, "tags": tags,
    }


def detect_type(path, info):
    if is_picture(path):
        return "picture"
    parts = [p.lower() for p in path.relative_to(FOOTAGE).parts[:-1]]
    if "screen" in parts:
        return "screen"
    if "real" in parts:
        return "real"
    if any(k.endswith((".make", ".model")) or k in ("make", "model") for k in info["tags"]):
        return "real"
    if re.search(r"screen|bildschirm", "/".join(parts + [path.name.lower()])):
        return "screen"
    if re.match(r"(IMG_|C\d{4}|DJI|GX|GH|GOPR|MVI_|DSC|PXL_)", path.name, re.I):
        return "real"
    size = {info["width"], info["height"]}
    camera_sizes = [{3840, 2160}, {4096, 2160}, {1920, 1080}, {1280, 720}, {5312, 2988}]
    return "real" if size in camera_sizes else "screen"


def load_index():
    """Index entries for files still in footage/. A full entry beats a test excerpt."""
    current = {identity(p): p for p in list_media()}
    best = {}
    for meta in VIDEOS.glob("*/meta.json"):
        m = load_json(meta)
        if m["identity"] not in current or m["settings"] != SETTINGS or m["model"] != MODEL:
            continue
        m["dir"] = meta.parent
        m["path"] = current[m["identity"]]
        old = best.get(m["identity"])
        if old is None or m["window"][1] - m["window"][0] > old["window"][1] - old["window"][0]:
            best[m["identity"]] = m
    return sorted(best.values(), key=lambda m: str(m["path"]))
