"""Curated model list for marketing work on an 8 GB GPU with 16 GB RAM.

Repo ids match Unsloth Studio's model catalog (checked against the unsloth repo on 2026-11-25).
VRAM figures are rough planning numbers; Studio's own plan_load estimate wins when it returns one.
Licenses change: the model card on Hugging Face is the controlling document. Check it before
using outputs commercially.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

Kind = Literal["image", "video"]


@dataclass(frozen=True)
class ModelInfo:
    alias: str
    repo: str
    kind: Kind
    display_name: str
    license: str
    commercial: Literal["yes", "conditional", "no", "check"]
    license_note: str
    fits_8gb: Literal["yes", "borderline", "no"]
    est_vram_mb: Optional[int]
    edit: bool = False
    notes: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("aliases")
        return d


MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(
        alias="flux-3-klein",
        repo="unsloth/flux-3-image-klein-GGUF",
        kind="image",
        display_name="FLUX.3 Image Klein (GGUF)",
        license="FLUX Kommunity License",
        commercial="conditional",
        license_note=(
            "Reported as free commercial use below US$5M annual revenue (VentureBeat, 2026-10-15); "
            "BFL's page says the Hugging Face model card's license controls. Read it before commercial use."
        ),
        fits_8gb="yes",
        est_vram_mb=5600,
        edit=True,
        notes="Best all-rounder: text-to-image plus editing with reference images. Use a Q4 or smaller GGUF.",
        aliases=("flux3", "flux-3-image-klein", "klein"),
    ),
    ModelInfo(
        alias="z-image-turbo",
        repo="unsloth/Z-Image-Turbo-GGUF",
        kind="image",
        display_name="Z-Image-Turbo (GGUF)",
        license="Apache-2.0",
        commercial="yes",
        license_note="Apache 2.0 upstream (Tongyi-MAI/Z-Image-Turbo).",
        fits_8gb="yes",
        est_vram_mb=6000,
        notes="Fast 8-step drafts and A/B variants. Text-to-image and img2img, no instruction editing.",
        aliases=("zimage", "z-image"),
    ),
    ModelInfo(
        alias="wan2.2-ti2v-5b",
        repo="unsloth/Wan2.2-TI2V-5B-GGUF",
        kind="video",
        display_name="Wan 2.2 TI2V 5B (GGUF)",
        license="Apache-2.0",
        commercial="yes",
        license_note="Apache 2.0 upstream (Wan-AI/Wan2.2-TI2V-5B).",
        fits_8gb="borderline",
        est_vram_mb=6500,
        notes=(
            "Text- or image-to-video. Start from an approved still (start_image) for product shots. "
            "Keep clips short (49 frames default). On an RTX 4060 with 16 GB RAM, Studio streams part of "
            "the model from RAM: an 81-frame 9:16 clip took about 2 hours. Close other apps first."
        ),
        aliases=("wan", "wan2.2", "wan-5b"),
    ),
    ModelInfo(
        alias="qwen-image-2.1",
        repo="unsloth/Qwen-Image-2.1-GGUF",
        kind="image",
        display_name="Qwen-Image 2.1 (GGUF)",
        license="See model card",
        commercial="check",
        license_note="Not verified. Read the model card before commercial use.",
        fits_8gb="borderline",
        est_vram_mb=6700,
        edit=True,
        notes="Strong text rendering, but slow on 8 GB and tight on 16 GB RAM.",
        aliases=("qwen-image",),
    ),
    ModelInfo(
        alias="ltx-2.5",
        repo="unsloth/LTX-2.5-GGUF",
        kind="video",
        display_name="LTX 2.5 distilled",
        license="See model card",
        commercial="check",
        license_note="Not verified.",
        fits_8gb="no",
        est_vram_mb=24000,
        notes="Studio's own fit tiers start at 24 GB of VRAM. Not for an 8 GB card.",
    ),
    ModelInfo(
        alias="minimax-h3",
        repo="unsloth/MiniMax-H3-GGUF",
        kind="video",
        display_name="MiniMax H3",
        license="See model card",
        commercial="check",
        license_note="Not verified.",
        fits_8gb="no",
        est_vram_mb=30000,
        notes="Studio's lowest fit tier is 30 GB VRAM + 80 GB RAM.",
    ),
)

DEFAULT_IMAGE = "flux-3-klein"
DEFAULT_VIDEO = "wan2.2-ti2v-5b"


def resolve(name: Optional[str], kind: Kind) -> tuple[Optional[ModelInfo], str]:
    """Map an alias or repo id to (curated entry or None, repo id to send to Studio)."""
    if not name:
        info = find(DEFAULT_IMAGE if kind == "image" else DEFAULT_VIDEO)
        assert info
        return info, info.repo
    info = find(name)
    return (info, info.repo) if info else (None, name.strip())


def find(name: str) -> Optional[ModelInfo]:
    key = name.strip().lower()
    for m in MODELS:
        if key in (m.alias, m.repo.lower(), *m.aliases):
            return m
        # A bare repo name, or the non-GGUF id of the same model.
        base = m.repo.lower().split("/", 1)[1].removesuffix("-gguf")
        if key.split("/")[-1].removesuffix("-gguf") == base:
            return m
    return None


def listing(kind: Optional[str] = None, include_unsuitable: bool = False) -> list[dict]:
    out = []
    for m in MODELS:
        if kind and kind != "all" and m.kind != kind:
            continue
        if not include_unsuitable and (m.fits_8gb == "no" or m.commercial == "no"):
            continue
        out.append(m.public())
    return out
