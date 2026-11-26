"""Marketing canvas presets and size helpers."""

from __future__ import annotations

from typing import Literal, Optional

ImagePreset = Literal[
    "square_post", "portrait_post", "story", "landscape", "youtube_thumbnail", "ad_banner", "custom"
]

IMAGE_PRESETS: dict[str, tuple[int, int]] = {
    "square_post": (1024, 1024),  # Instagram / Facebook feed 1:1
    "portrait_post": (896, 1120),  # 4:5 feed post
    "story": (864, 1536),  # 9:16 stories, reels and TikTok covers
    "landscape": (1536, 864),  # 16:9
    "youtube_thumbnail": (1536, 864),
    "ad_banner": (1248, 832),  # 3:2 display ad
}

Aspect = Literal["9:16", "16:9", "1:1", "4:5"]


def snap(value: int, multiple: Optional[int]) -> int:
    m = multiple or 16
    return max(m, int(round(value / m)) * m)


def image_size(
    preset: str, width: Optional[int], height: Optional[int], multiple: Optional[int], max_side: int = 1536
) -> tuple[int, int, list[str]]:
    notes: list[str] = []
    if width and height:
        w, h = width, height
    else:
        w, h = IMAGE_PRESETS.get(preset, IMAGE_PRESETS["square_post"])
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / longest
        w, h = int(w * scale), int(h * scale)
        notes.append(f"Scaled down to fit {max_side}px on the long side for an 8 GB GPU.")
    sw, sh = snap(w, multiple), snap(h, multiple)
    if (sw, sh) != (w, h):
        notes.append(f"Rounded to {sw}x{sh} (multiples of {multiple or 16}).")
    return sw, sh, notes


def _ratio(size: str) -> Optional[float]:
    try:
        w, h = size.lower().split("x")
        return int(w) / int(h)
    except (ValueError, ZeroDivisionError):
        return None


def video_size(aspect: str, presets: list[str]) -> Optional[str]:
    """Pick the smallest of Studio's size presets matching the aspect ratio."""
    target = {"9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0, "4:5": 4 / 5}.get(aspect)
    if target is None or not presets:
        return None
    scored = []
    for p in presets:
        r = _ratio(p)
        if r is None:
            continue
        w, h = (int(x) for x in p.lower().split("x"))
        scored.append((abs(r - target), w * h, p))
    if not scored:
        return None
    scored.sort()
    best_err = scored[0][0]
    close = [s for s in scored if s[0] - best_err < 0.05]
    return min(close, key=lambda s: s[1])[2]


# Wan 2.2 TI2V-5B: frame counts are 4n+1; 81 frames is about 3.4 s at 24 fps.
SAFE_MAX_FRAMES = 81


def clamp_frames(num_frames: Optional[int], allow_long: bool) -> tuple[Optional[int], list[str]]:
    if num_frames is None:
        return None, []
    notes = []
    n = num_frames
    if not allow_long and n > SAFE_MAX_FRAMES:
        n = SAFE_MAX_FRAMES
        notes.append(f"Clamped to {SAFE_MAX_FRAMES} frames for an 8 GB GPU (pass allow_long=true to override).")
    if (n - 1) % 4:
        n = ((n - 1) // 4) * 4 + 1
        notes.append(f"Rounded to {n} frames (4n+1).")
    return max(n, 5), notes
