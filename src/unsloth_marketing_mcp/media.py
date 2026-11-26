"""Local media helpers: path safety, previews, video contact sheets, recipes and brand overlays."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import Settings

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv"}
INLINE_LIMIT = 3_500_000  # Studio takes up to 4 MiB of inline data in one MCP request


class PathError(ValueError):
    pass


def safe_path(settings: Settings, raw: str, must_exist: bool = True) -> Path:
    """Resolve a user path; it must sit inside the workspace or an allowed input folder."""
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = settings.workspace / p
    p = p.resolve()
    roots = settings.input_roots()
    if not any(p == r or r in p.parents for r in roots):
        allowed = ", ".join(str(r) for r in roots)
        raise PathError(
            f"{p} is outside the allowed folders ({allowed}). Copy it into the workspace "
            "or add its folder to MARKETING_INPUT_DIRS."
        )
    if must_exist and not p.is_file():
        raise PathError(f"{p} does not exist.")
    return p


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def studio_image_input(settings: Settings, path: Path) -> dict[str, str]:
    """Studio reads a path when it runs on this computer; otherwise send the image inline."""
    if settings.studio_is_local:
        return {"path": str(path)}
    data = path.read_bytes()
    mime = {".png": "image/png", ".webp": "image/webp"}.get(path.suffix.lower(), "image/jpeg")
    if len(data) > INLINE_LIMIT:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        img.thumbnail((2048, 2048))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)
        data, mime = buf.getvalue(), "image/jpeg"
    return {"data_url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}


def make_preview(src: Path, dest: Path, max_edge: int = 1024) -> Path:
    img = ImageOps.exif_transpose(Image.open(src))
    if img.mode not in ("RGB", "L"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.convert("RGBA").split()[-1])
        img = bg
    img.thumbnail((max_edge, max_edge), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(dest, "JPEG", quality=82, optimize=True)
    return dest


def _ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def video_duration(path: Path) -> Optional[float]:
    probe = shutil.which("ffprobe")
    if not probe:
        return None
    try:
        out = subprocess.run(
            [probe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        return float(out.stdout.strip())
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def contact_sheet(video: Path, dest: Path, tile_w: int = 512) -> Optional[Path]:
    """A 2x2 grid of frames at 0%, 33%, 66% and ~100% so Claude can judge motion. Needs ffmpeg."""
    ff = _ffmpeg()
    if not ff:
        return None
    dur = video_duration(video) or 3.0
    frames: list[Image.Image] = []
    for frac in (0.0, 0.33, 0.66, 0.97):
        try:
            out = subprocess.run(
                [ff, "-v", "error", "-ss", f"{dur * frac:.3f}", "-i", str(video), "-frames:v", "1",
                 "-f", "image2pipe", "-vcodec", "png", "-"],
                capture_output=True, timeout=60,
            )
            if out.returncode == 0 and out.stdout:
                frames.append(Image.open(io.BytesIO(out.stdout)).convert("RGB"))
        except (OSError, subprocess.SubprocessError):
            pass
    if not frames:
        return None
    w = tile_w
    h = int(frames[0].height * w / frames[0].width)
    sheet = Image.new("RGB", (w * 2, h * 2), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for i, f in enumerate(frames):
        x, y = (i % 2) * w, (i // 2) * h
        sheet.paste(f.resize((w, h), Image.LANCZOS), (x, y))
        draw.text((x + 8, y + 6), f"{int((0, 33, 66, 100)[i])}%", fill=(255, 255, 255))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, "JPEG", quality=82)
    return dest


def write_recipe(path: Path, recipe: dict[str, Any]) -> Path:
    path.write_text(json.dumps(recipe, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ---- brand overlay -------------------------------------------------------------------------

def _hex(c: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    c = (c or "").strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
    except (ValueError, IndexError):
        return default


def _font(size: int, font_path: Optional[Path]) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [str(font_path)] if font_path else []
    candidates += ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "segoeuib.ttf"]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}".strip()
            if draw.textlength(trial, font=font) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def brand_overlay(
    src: Path,
    dest: Path,
    *,
    logo: Optional[Path] = None,
    logo_position: str = "top-right",
    logo_scale: float = 0.18,
    headline: Optional[str] = None,
    cta: Optional[str] = None,
    text_color: str = "#FFFFFF",
    accent_color: str = "#C9A227",
    font_path: Optional[Path] = None,
    safe_margin: float = 0.05,
) -> Path:
    """Deterministic overlay: crisp logo, headline with a soft scrim, and a CTA pill.

    Diffusion models garble small text and logos; adding them here keeps them exact.
    """
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGBA")
    W, H = img.size
    m = int(min(W, H) * safe_margin)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    fg = _hex(text_color, (255, 255, 255))
    accent = _hex(accent_color, (201, 162, 39))

    bottom = H - m
    if cta:
        f = _font(max(18, W // 26), font_path)
        tw = draw.textlength(cta, font=f)
        th = f.size if hasattr(f, "size") else 20
        pad_x, pad_y = th, int(th * 0.55)
        bw, bh = int(tw + 2 * pad_x), int(th + 2 * pad_y)
        x0 = (W - bw) // 2
        y0 = bottom - bh
        draw.rounded_rectangle((x0, y0, x0 + bw, y0 + bh), radius=bh // 2, fill=accent + (255,))
        lum = 0.299 * accent[0] + 0.587 * accent[1] + 0.114 * accent[2]
        draw.text((x0 + pad_x, y0 + pad_y - th * 0.1), cta, font=f, fill=(20, 20, 20) if lum > 150 else (255, 255, 255))
        bottom = y0 - m // 2
    if headline:
        f = _font(max(24, W // 14), font_path)
        lines = _wrap(draw, headline, f, W - 2 * m)
        lh = int((f.size if hasattr(f, "size") else 24) * 1.15)
        block = lh * len(lines)
        top = bottom - block
        scrim = Image.new("L", (1, 256))
        for i in range(256):
            scrim.putpixel((0, i), int(170 * (i / 255) ** 1.5))
        sh = min(H, block + 3 * m + (H - bottom))
        scrim = scrim.resize((W, sh))
        layer.paste((0, 0, 0, 255), (0, H - sh), scrim)
        draw = ImageDraw.Draw(layer)
        for i, line in enumerate(lines):
            lw = draw.textlength(line, font=f)
            draw.text(((W - lw) / 2, top + i * lh), line, font=f, fill=fg + (255,))
    if logo:
        lg = ImageOps.exif_transpose(Image.open(logo)).convert("RGBA")
        target_w = max(32, int(W * logo_scale))
        lg = lg.resize((target_w, max(1, int(lg.height * target_w / lg.width))), Image.LANCZOS)
        pos = {
            "top-left": (m, m),
            "top-right": (W - m - lg.width, m),
            "bottom-left": (m, H - m - lg.height),
            "bottom-right": (W - m - lg.width, H - m - lg.height),
            "top-center": ((W - lg.width) // 2, m),
        }.get(logo_position, (W - m - lg.width, m))
        layer.alpha_composite(lg, pos)
    out = Image.alpha_composite(img, layer).convert("RGB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, "PNG")
    return dest
