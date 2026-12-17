"""
Share video maker: turns a finished song into a vertical (9:16) lyric video
for TikTok, Instagram Reels, YouTube Shorts and WhatsApp.

- Themed gradient background per occasion
- Title (e.g. "Happy Birthday, Ayesha") at the top
- The current lyric line large in the middle, the next line dimmed below it
- A live waveform that moves with the music
- A "Made with <APP_NAME>" watermark on every frame, and a closing card

Lyric timing: if a Groq key is given, Whisper finds where the singing is and the
lines are spread over the sung parts only (instrumental breaks are skipped).
Without a key, lines are spread evenly over the song.
"""

from __future__ import annotations

import glob
import io
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

W, H = 720, 1280
FPS = 30

THEMES = {
    "birthday":    ((255, 94, 135), (255, 168, 76)),    # pink -> orange
    "wedding":     ((92, 18, 46), (196, 140, 52)),      # maroon -> gold
    "anniversary": ((76, 32, 120), (226, 92, 132)),     # purple -> rose
    "custom":      ((28, 36, 92), (20, 150, 150)),      # indigo -> teal
}

# ---------------------------------------------------------------- fonts / scripts
_FONT_CANDIDATES = {
    "urdu":       ["NotoNastaliqUrdu-Bold.ttf", "NotoNastaliqUrdu-Regular.ttf", "NotoNaskhArabic-Bold.ttf",
                   "NotoSansArabic-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "arabic":     ["NotoNaskhArabic-Bold.ttf", "NotoSansArabic-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "devanagari": ["NotoSansDevanagari-Bold.ttf", "NotoSerifDevanagari-Bold.ttf"],
    "gurmukhi":   ["NotoSansGurmukhi-Bold.ttf"],
    "bengali":    ["NotoSansBengali-Bold.ttf", "NotoSerifBengali-Bold.ttf"],
    "cjk":        ["NotoSansCJK-Bold.ttc", "NotoSansCJKsc-Bold.otf", "wqy-zenhei.ttc"],
    "latin":      ["Poppins-Bold.ttf", "NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "latin_reg":  ["Poppins-Medium.ttf", "NotoSans-Regular.ttf", "DejaVuSans.ttf"],
}
_font_path_cache: dict[str, str | None] = {}


def _find_font(kind: str) -> str | None:
    if kind in _font_path_cache:
        return _font_path_cache[kind]
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
    for name in _FONT_CANDIDATES.get(kind, []) + _FONT_CANDIDATES["latin"]:
        for base in (here, "/usr/share/fonts", "/usr/local/share/fonts"):
            hits = glob.glob(os.path.join(base, "**", name), recursive=True)
            if hits:
                _font_path_cache[kind] = hits[0]
                return hits[0]
    _font_path_cache[kind] = None
    return None


_URDU_ONLY = set("ٹڈڑںےۓہھگچپژ")


def _script_of(text: str) -> str:
    if any(ch in _URDU_ONLY for ch in text):
        return "urdu"
    for ch in text:
        o = ord(ch)
        if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFEFF:
            return "arabic"
        if 0x0900 <= o <= 0x097F:
            return "devanagari"
        if 0x0A00 <= o <= 0x0A7F:
            return "gurmukhi"
        if 0x0980 <= o <= 0x09FF:
            return "bengali"
        if 0x3040 <= o <= 0x30FF or 0x4E00 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF:
            return "cjk"
    return "latin"


def _font(text: str, size: int, regular: bool = False) -> ImageFont.FreeTypeFont:
    script = _script_of(text)
    kind = "latin_reg" if (regular and script == "latin") else script
    path = _find_font(kind)
    if path is None:
        return ImageFont.load_default(size=size)
    try:
        return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM
                                  if features.check("raqm") else ImageFont.Layout.BASIC)
    except Exception:
        return ImageFont.truetype(path, size)


def _prep(text: str) -> tuple[str, dict]:
    """Right-to-left text: let RAQM shape it, or fall back to arabic_reshaper + bidi."""
    if _script_of(text) not in ("arabic", "urdu"):
        return text, {}
    if features.check("raqm"):
        return text, {"direction": "rtl"}
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text)), {}
    except Exception:
        return text, {}


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        t, kw = _prep(trial)
        if draw.textlength(t, font=font, **kw) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _draw_centered(draw, text, y, size, fill, max_w=620, regular=False, line_gap=1.18,
                   max_lines=4) -> int:
    """Draw wrapped, centred text starting at y. Returns the y after the block."""
    font = _font(text, size, regular)
    lines = _wrap(draw, text, font, max_w)[:max_lines]
    for line in lines:
        t, kw = _prep(line)
        tw = draw.textlength(t, font=font, **kw)
        draw.text(((W - tw) / 2, y), t, font=font, fill=fill, **kw)
        y += int(size * line_gap)
    return y


# ---------------------------------------------------------------- slides
@dataclass
class VideoInfo:
    title: str
    subtitle: str = ""
    theme: str = "custom"
    app_name: str = "VoiceClone Studio"
    app_url: str = ""


def _background(theme: str) -> Image.Image:
    top, bottom = THEMES.get(theme, THEMES["custom"])
    grad = Image.new("RGB", (1, H))
    for y in range(H):
        t = y / (H - 1)
        grad.putpixel((0, y), tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)))
    img = grad.resize((W, H)).convert("RGBA")
    # soft light blobs for depth
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    g.ellipse((-160, 140, 420, 720), fill=(255, 255, 255, 38))
    g.ellipse((380, 760, 980, 1360), fill=(255, 255, 255, 30))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(60)))
    # darker band behind the lyrics for contrast
    band = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(band).rounded_rectangle((40, 430, W - 40, 860), radius=36, fill=(0, 0, 0, 70))
    return Image.alpha_composite(img, band)


def _base_frame(info: VideoInfo) -> Image.Image:
    img = _background(info.theme)
    d = ImageDraw.Draw(img)
    y = _draw_centered(d, info.title, 120, 50, (255, 255, 255, 255), max_lines=2)
    if info.subtitle:
        _draw_centered(d, info.subtitle, y + 10, 26, (255, 255, 255, 210), regular=True, max_lines=1)
    # watermark pill
    mark = f"Made with {info.app_name}"
    f = _font(mark, 24)
    tw = d.textlength(mark, font=f)
    pad, ph, py = 26, 52, H - 112
    d.rounded_rectangle(((W - tw) / 2 - pad, py, (W + tw) / 2 + pad, py + ph), radius=26,
                        fill=(0, 0, 0, 110))
    d.text(((W - tw) / 2, py + 11), mark, font=f, fill=(255, 255, 255, 235))
    return img


def _lyric_frame(base: Image.Image, line: str, next_line: str) -> Image.Image:
    img = base.copy()
    d = ImageDraw.Draw(img)
    size = 54 if len(line) < 40 else 44
    y = _draw_centered(d, line, 500, size, (255, 255, 255, 255), max_lines=3) if line else 560
    if next_line:
        _draw_centered(d, next_line, max(y + 30, 700), 30, (255, 255, 255, 140), regular=True,
                       max_lines=2)
    return img


def _end_frame(base: Image.Image, info: VideoInfo) -> Image.Image:
    img = base.copy()
    d = ImageDraw.Draw(img)
    y = _draw_centered(d, "Make a song in your own voice", 540, 44, (255, 255, 255, 255))
    _draw_centered(d, info.app_url or info.app_name, y + 24, 32, (255, 255, 255, 215), regular=True)
    return img


# ---------------------------------------------------------------- timing
def lyric_lines(lyrics: str) -> list[str]:
    out = []
    for raw in lyrics.splitlines():
        s = raw.strip()
        if not s or re.fullmatch(r"\[.*\]|\(.*\)", s):
            continue
        out.append(s)
    return out


def _duration(path: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "json", path], capture_output=True, text=True, check=True)
    return float(json.loads(r.stdout)["format"]["duration"])


def vocal_intervals_groq(mp3_bytes: bytes, api_key: str) -> list[tuple[float, float]]:
    """Use Groq Whisper to find where the singing is. Returns merged (start, end) intervals."""
    from groq import Groq

    client = Groq(api_key=api_key)
    res = client.audio.transcriptions.create(
        file=("song.mp3", mp3_bytes), model="whisper-large-v3-turbo",
        response_format="verbose_json")
    segs = getattr(res, "segments", None)
    if segs is None and isinstance(res, dict):
        segs = res.get("segments")
    spans = []
    for s in segs or []:
        st = s["start"] if isinstance(s, dict) else s.start
        en = s["end"] if isinstance(s, dict) else s.end
        if en - st > 0.3:
            spans.append((float(st), float(en)))
    spans.sort()
    merged: list[list[float]] = []
    for a, b in spans:
        if merged and a - merged[-1][1] < 1.2:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def plan_timing(lines: list[str], duration: float,
                intervals: list[tuple[float, float]] | None) -> list[tuple[str, float]]:
    """Return (line, start_time) for each line, spread over the sung parts."""
    if not lines:
        return []
    if not intervals or sum(b - a for a, b in intervals) < 0.25 * duration:
        intervals = [(min(2.0, duration * 0.06), duration * 0.94)]
    total = sum(b - a for a, b in intervals)
    weights = [len(l) + 8 for l in lines]
    wsum = sum(weights)

    def at(vocal_t: float) -> float:  # vocal time -> real time
        for a, b in intervals:
            if vocal_t <= b - a:
                return a + vocal_t
            vocal_t -= b - a
        return intervals[-1][1]

    out, acc = [], 0.0
    for line, w in zip(lines, weights):
        out.append((line, at(total * acc / wsum)))
        acc += w
    return out


# ---------------------------------------------------------------- render
def make_share_video(mp3_bytes: bytes, lyrics: str, info: VideoInfo,
                     groq_key: str = "", progress=None) -> bytes:
    """Build the MP4 and return its bytes."""
    def step(p, msg):
        if progress:
            progress(p, msg)

    with tempfile.TemporaryDirectory() as tmp:
        song = os.path.join(tmp, "song.mp3")
        with open(song, "wb") as f:
            f.write(mp3_bytes)
        dur = _duration(song)

        step(0.1, "Finding where the singing is…")
        intervals = None
        if groq_key:
            try:
                intervals = vocal_intervals_groq(mp3_bytes, groq_key)
            except Exception:
                intervals = None
        timing = plan_timing(lyric_lines(lyrics), dur, intervals)

        step(0.3, "Drawing lyric slides…")
        base = _base_frame(info)
        slides: list[tuple[str, float]] = []   # (png path, start time)
        intro = os.path.join(tmp, "s000.png")
        first = timing[0][0] if timing else ""
        _lyric_frame(base, "", first).convert("RGB").save(intro)
        slides.append((intro, 0.0))
        for i, (line, t0) in enumerate(timing):
            nxt = timing[i + 1][0] if i + 1 < len(timing) else ""
            p = os.path.join(tmp, f"s{i + 1:03d}.png")
            _lyric_frame(base, line, nxt).convert("RGB").save(p)
            slides.append((p, max(t0, 0.0)))
        end_t = max(dur - 3.0, (timing[-1][1] + 2.0) if timing else 0.0)
        if end_t < dur - 0.5:
            p = os.path.join(tmp, "s999.png")
            _end_frame(base, info).convert("RGB").save(p)
            slides.append((p, end_t))

        # concat list with durations
        slides.sort(key=lambda s: s[1])
        lst = os.path.join(tmp, "slides.txt")
        with open(lst, "w") as f:
            for i, (p, t0) in enumerate(slides):
                t1 = slides[i + 1][1] if i + 1 < len(slides) else dur
                f.write(f"file '{p}'\nduration {max(t1 - t0, 0.04):.3f}\n")
            f.write(f"file '{slides[-1][0]}'\n")

        step(0.5, "Rendering video…")
        out = os.path.join(tmp, "share.mp4")
        fc = (f"[0:v]fps={FPS},format=rgba[bg];"
              f"[1:a]dynaudnorm,showwaves=s=640x170:mode=cline:scale=sqrt:draw=full:rate={FPS}:colors=0xFFFFFF,format=rgba[w];"
              f"[bg][w]overlay=40:925:shortest=0,format=yuv420p[v]")
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "concat", "-safe", "0", "-i", lst, "-i", song,
               "-filter_complex", fc, "-map", "[v]", "-map", "1:a",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-c:a", "aac", "-b:a", "160k", "-t", f"{dur:.3f}",
               "-movflags", "+faststart", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {r.stderr[-800:]}")
        step(1.0, "Done")
        with open(out, "rb") as f:
            return f.read()
