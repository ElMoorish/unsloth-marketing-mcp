"""MCP tools exposed to Claude Desktop."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image
from pydantic import Field

from . import __version__, hardware, registry
from .config import Settings
from .jobs import JobManager, JobStore
from .media import (
    IMAGE_EXTS,
    VIDEO_EXTS,
    PathError,
    brand_overlay,
    contact_sheet,
    make_preview,
    safe_path,
    studio_image_input,
)
from .pipeline import Pipeline
from .presets import IMAGE_PRESETS, clamp_frames, image_size
from .studio import Studio, StudioError

INSTRUCTIONS = """\
Local marketing image and video generation through Unsloth Studio, tuned for 8 GB GPUs.
Workflow: call studio_check first. Make stills with generate_marketing_image, look at them with
inspect_asset, then animate the approved still with generate_marketing_video(start_image=...).
Video always runs as a background job: poll get_job_status(job_id, wait_s=45) until it is completed,
then inspect_asset on its preview_path (a 2x2 contact sheet). Put exact logos, prices and CTAs on
with add_brand_overlay instead of asking the model to draw text. Paths are inside the workspace.
"""


def build(settings: Optional[Settings] = None, studio_transport: Any = None) -> FastMCP:
    s = settings or Settings.from_env()
    s.workspace.mkdir(parents=True, exist_ok=True)
    studio = Studio(s, studio_transport)
    pipe = Pipeline(s, studio)
    store = JobStore(s.state_dir / "jobs.sqlite3")
    mgr = JobManager(store, {"image": pipe.image, "video": pipe.video})
    mcp = FastMCP("unsloth-marketing-studio", instructions=INSTRUCTIONS, version=__version__)

    def job_view(job) -> dict[str, Any]:
        if job is None:
            raise ToolError("Unknown job id.")
        view = {
            "job_id": job["id"],
            "kind": job["kind"],
            "status": job["status"],
            "stage": job["stage"],
            "progress_percent": job["progress"],
            "error": job["error"],
        }
        if job["status"] == "queued":
            view["queue_position"] = store.queue_position(job["id"])
        if job["result"]:
            view.update(job["result"])
        if job["status"] not in ("completed", "failed", "cancelled", "interrupted"):
            view["next_step"] = f"Call get_job_status(job_id='{job['id']}', wait_s={s.max_tool_wait_s})."
        elif job["status"] == "completed":
            view["next_step"] = "Call inspect_asset on a preview_path to review it."
        return {k: v for k, v in view.items() if v is not None}

    def resolve_inputs(paths: list[str]) -> list[Path]:
        try:
            return [safe_path(s, p) for p in paths]
        except PathError as e:
            raise ToolError(str(e)) from e

    def dedupe_key(kind: str, params: dict[str, Any]) -> str:
        body = json.dumps({k: v for k, v in params.items() if not k.startswith("_")}, sort_keys=True)
        return hashlib.sha256(f"{kind}:{body}".encode()).hexdigest()

    # ------------------------------------------------------------------------------------
    @mcp.tool(annotations={"readOnlyHint": True})
    async def studio_check() -> dict[str, Any]:
        """Check that Unsloth Studio is reachable and what it has loaded, plus GPU VRAM, temperature and free RAM on this PC. Call this first."""
        t = hardware.read_telemetry()
        out: dict[str, Any] = {
            "connector_version": __version__,
            "studio_url": s.studio_url,
            "workspace": str(s.workspace),
            "hardware": t.as_dict(),
            "queue": {"running": mgr.current, "queued": len([j for j in store.unfinished() if j["status"] == "queued"])},
        }
        try:
            st = await studio.ping()
            out["studio"] = {
                "reachable": True,
                "image_model": (st.get("image") or {}).get("model"),
                "video_model": (st.get("video") or {}).get("model"),
                "chat_models": [m.get("id") for m in (st.get("chat") or {}).get("loaded", [])],
                "image_defaults": (st.get("image") or {}).get("generation_defaults"),
                "video_size_presets": (st.get("video") or {}).get("size_presets"),
                "busy": bool((st.get("image") or {}).get("generating") or (st.get("video") or {}).get("generating")),
            }
        except StudioError as e:
            out["studio"] = {"reachable": False, "error": str(e)}
        adm = hardware.admit(
            need_vram_mb=None, min_free_ram_mb=s.min_free_ram_mb, vram_buffer_mb=s.vram_buffer_mb,
            max_gpu_temp_c=s.max_gpu_temp_c, model_already_loaded=False, telemetry=t,
        )
        out["ready_for_jobs"] = adm.ok and out["studio"].get("reachable", False)
        out["blockers"] = adm.reasons
        out["warnings"] = adm.warnings
        return out

    @mcp.tool(annotations={"readOnlyHint": True})
    async def list_marketing_models(
        kind: Literal["all", "image", "video"] = "all",
        include_unsuitable: Annotated[bool, Field(description="Also list models too big for 8 GB or with unclear licenses.")] = False,
    ) -> dict[str, Any]:
        """Curated models for marketing work on an 8 GB GPU, with license notes, plus whether Studio has each one downloaded."""
        models = registry.listing(kind, include_unsuitable)
        try:
            local = await studio.call("list_models", {}, timeout=60)
            have = {str(m.get("id", "")).lower() for m in local.get("models", [])}
            for m in models:
                m["downloaded"] = any(registry.find(h) and registry.find(h).alias == m["alias"] for h in have)
        except StudioError as e:
            models.append({"note": f"Could not read Studio's model list: {e}"})
        return {
            "models": models,
            "defaults": {"image": registry.DEFAULT_IMAGE, "video": registry.DEFAULT_VIDEO},
            "license_reminder": "Licenses are summaries, not legal advice. The Hugging Face model card is the controlling document.",
        }

    @mcp.tool
    async def generate_marketing_image(
        prompt: Annotated[str, Field(description="Full visual description. Describe the scene; leave small text, logos and prices to add_brand_overlay.")],
        preset: Annotated[str, Field(description=f"Canvas: one of {', '.join(IMAGE_PRESETS)} or custom.")] = "square_post",
        width: Optional[int] = None,
        height: Optional[int] = None,
        model: Annotated[Optional[str], Field(description="Alias from list_marketing_models or a Hugging Face repo id. Default flux-3-klein.")] = None,
        variants: Annotated[int, Field(ge=1, le=8, description="How many images, one seed each (A/B variants).")] = 1,
        seed: Optional[int] = None,
        negative_prompt: Optional[str] = None,
        edit_image: Annotated[Optional[str], Field(description="Workspace path of an image to edit or restyle (img2img / instruction edit).")] = None,
        edit_mode: Literal["edit", "img2img", "reference"] = "edit",
        strength: Annotated[Optional[float], Field(ge=0.05, le=1.0, description="img2img only: how much to redraw.")] = None,
        reference_images: Annotated[Optional[list[str]], Field(max_length=9, description="Workspace paths of product or style references (needs edit_image as the hero).")] = None,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
        campaign: Annotated[str, Field(description="Output subfolder name.")] = "default",
        wait_s: Annotated[Optional[int], Field(ge=0, le=200, description="Seconds to wait before returning a job id instead.")] = None,
    ) -> dict[str, Any]:
        """Generate marketing stills with the image model in Unsloth Studio (loads it if needed). Saves full-size PNGs, 1024 px previews and a .recipe.json per image in the workspace. Returns the files, or a job id if it takes longer than wait_s."""
        info, repo = registry.resolve(model, "image")
        if info and info.kind != "image":
            raise ToolError(f"{info.alias} is a video model. Use generate_marketing_video.")
        if info and info.fits_8gb == "no":
            raise ToolError(f"{info.display_name} does not fit an 8 GB GPU: {info.notes}")
        if reference_images and not edit_image:
            raise ToolError("reference_images need edit_image as the hero image.")
        w, h, notes = image_size(preset, width, height, 16)
        params: dict[str, Any] = {
            "prompt": prompt, "preset": preset, "width": w, "height": h, "model": repo,
            "negative_prompt": negative_prompt, "steps": steps, "guidance": guidance,
            "campaign": campaign, "_notes": notes,
        }
        if variants > 1:
            base = seed if seed is not None else int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:4], "big")
            params["seeds"] = [base + i for i in range(variants)]
        elif seed is not None:
            params["seed"] = seed
        inputs: dict[str, Any] = {}
        input_paths: list[str] = []
        if edit_image:
            (p,) = resolve_inputs([edit_image])
            inputs["init_image"] = studio_image_input(s, p)
            input_paths.append(str(p))
            params["workflow"] = None if edit_mode == "img2img" else edit_mode
            params["strength"] = strength if edit_mode == "img2img" else None
            if info and not info.edit and edit_mode != "img2img":
                notes.append(f"{info.display_name} may not support instruction edits; consider flux-3-klein.")
        if reference_images:
            refs = resolve_inputs(reference_images)
            inputs["reference_images"] = [studio_image_input(s, r) for r in refs]
            input_paths += [str(r) for r in refs]
        params["_inputs"] = inputs
        params["_input_paths"] = input_paths
        job, dup = mgr.submit("image", params, dedupe_key("image", {**params, "input_files": input_paths}))
        done = await mgr.wait(job.id, s.max_tool_wait_s if wait_s is None else wait_s)
        view = job_view(done)
        if dup:
            view["note"] = "An identical request was already running; this is that job."
        return view

    @mcp.tool
    async def generate_marketing_video(
        prompt: Annotated[str, Field(description="Describe the motion and camera: slow push-in, orbit, pour, steam, fabric. Avoid fast close-up faces on small models.")],
        start_image: Annotated[Optional[str], Field(description="Workspace path of an approved still to animate (recommended for product shots).")] = None,
        end_image: Annotated[Optional[str], Field(description="Workspace path of the frame to end on, if the model supports it.")] = None,
        aspect: Literal["9:16", "16:9", "1:1", "4:5"] = "9:16",
        size: Annotated[Optional[str], Field(description="Exact WIDTHxHEIGHT from studio_check video_size_presets; overrides aspect.")] = None,
        num_frames: Annotated[Optional[int], Field(ge=5, le=1024, description="Frame count (4n+1). Default 49 (about 2 s at 24 fps). Up to 81 without allow_long; each extra frame costs minutes on 8 GB.")] = None,
        seconds: Annotated[Optional[float], Field(gt=0, le=20, description="Length in seconds instead of num_frames.")] = None,
        fps: Optional[int] = None,
        model: Annotated[Optional[str], Field(description="Default wan2.2-ti2v-5b.")] = None,
        seed: Optional[int] = None,
        negative_prompt: Optional[str] = None,
        steps: Optional[int] = None,
        allow_long: Annotated[bool, Field(description="Allow more than 81 frames. Slow and may run out of memory on 8 GB.")] = False,
        campaign: str = "default",
    ) -> dict[str, Any]:
        """Start a marketing video clip in Unsloth Studio as a background job and return its job id at once. Follow it with get_job_status. The finished MP4, a contact sheet and a .recipe.json land in the workspace."""
        info, repo = registry.resolve(model, "video")
        if info and info.kind != "video":
            raise ToolError(f"{info.alias} is an image model. Use generate_marketing_image.")
        if info and info.fits_8gb == "no" and not allow_long:
            raise ToolError(f"{info.display_name} does not fit an 8 GB GPU: {info.notes}")
        notes: list[str] = []
        if seconds is None and num_frames is None:
            num_frames = 49
        if seconds is not None and num_frames is not None:
            raise ToolError("Give seconds or num_frames, not both.")
        if seconds is not None and not allow_long and seconds > 5:
            seconds = 5.0
            notes.append("Clamped to 5 seconds for an 8 GB GPU (pass allow_long=true to override).")
        num_frames, n2 = clamp_frames(num_frames, allow_long)
        notes += n2
        params: dict[str, Any] = {
            "prompt": prompt, "aspect": aspect, "size": size, "num_frames": num_frames,
            "seconds": seconds, "fps": fps, "model": repo, "seed": seed,
            "negative_prompt": negative_prompt, "steps": steps, "campaign": campaign, "_notes": notes,
        }
        inputs: dict[str, Any] = {}
        input_paths: list[str] = []
        for key, raw in (("first_frame", start_image), ("last_frame", end_image)):
            if raw:
                (p,) = resolve_inputs([raw])
                inputs[key] = studio_image_input(s, p)
                input_paths.append(str(p))
        params["_inputs"] = inputs
        params["_input_paths"] = input_paths
        job, dup = mgr.submit("video", params, dedupe_key("video", {**params, "input_files": input_paths}))
        view = job_view(await mgr.wait(job.id, 1.0))
        view["expected"] = "On an 8 GB GPU with 16 GB RAM a clip can take 30-100 minutes (an 81-frame 9:16 clip took about 2 hours in testing). Poll with get_job_status; the user can keep working."
        if dup:
            view["note"] = "An identical request was already running; this is that job."
        return view

    @mcp.tool(annotations={"readOnlyHint": True})
    async def get_job_status(
        job_id: str,
        wait_s: Annotated[int, Field(ge=0, le=200, description="Wait up to this long for the job to finish. 45 is safe for Claude Desktop.")] = 45,
    ) -> dict[str, Any]:
        """Status, progress and (when completed) output file paths of a job."""
        return job_view(await mgr.wait(job_id, min(wait_s, 200)))

    @mcp.tool(annotations={"readOnlyHint": True})
    async def list_jobs(limit: Annotated[int, Field(ge=1, le=100)] = 10) -> dict[str, Any]:
        """Recent jobs, newest first."""
        jobs = []
        for j in store.recent(limit):
            jobs.append({"job_id": j["id"], "kind": j["kind"], "status": j["status"], "stage": j["stage"],
                         "prompt": (j["params"].get("prompt") or "")[:80], "error": j["error"]})
        return {"jobs": jobs}

    @mcp.tool
    async def cancel_job(job_id: str) -> dict[str, Any]:
        """Cancel a queued or running job. A running image stops at Studio's next step; a running video is cancelled in Studio."""
        job = store.get(job_id)
        if not job:
            raise ToolError("Unknown job id.")
        state = mgr.request_cancel(job_id)
        if state == "cancelling" and job["kind"] == "image":
            try:
                await studio.call("cancel", {"kind": "image"}, timeout=30)
            except StudioError:
                pass
        return {"job_id": job_id, "state": state}

    @mcp.tool(annotations={"readOnlyHint": True})
    async def inspect_asset(
        path: Annotated[str, Field(description="Workspace path of an image or video (a video shows as a 2x2 contact sheet).")],
        max_edge_px: Annotated[int, Field(ge=256, le=1568)] = 1024,
    ) -> Image:
        """Show an image or a video's contact sheet to Claude so it can review composition, product fidelity and text. Returns only the picture."""
        try:
            p = safe_path(s, path)
        except PathError as e:
            raise ToolError(str(e)) from e
        ext = p.suffix.lower()
        cache = s.state_dir / "inspect"
        key = hashlib.sha1(f"{p}:{p.stat().st_mtime_ns}:{max_edge_px}".encode()).hexdigest()[:16]
        if ext in VIDEO_EXTS:
            sheet = contact_sheet(p, cache / f"{key}_sheet.jpg")
            if sheet is None:
                raise ToolError("Reviewing a video needs ffmpeg on PATH.")
            src = sheet
        elif ext in IMAGE_EXTS:
            src = p
        else:
            raise ToolError(f"Unsupported file type {ext}.")
        preview = make_preview(src, cache / f"{key}.jpg", max_edge_px)
        return Image(path=preview)

    @mcp.tool
    async def add_brand_overlay(
        image_path: str,
        logo_path: Annotated[Optional[str], Field(description="Workspace path of a transparent PNG logo.")] = None,
        logo_position: Literal["top-left", "top-right", "bottom-left", "bottom-right", "top-center"] = "top-right",
        logo_scale: Annotated[float, Field(ge=0.05, le=0.5, description="Logo width as a share of image width.")] = 0.18,
        headline: Optional[str] = None,
        cta: Annotated[Optional[str], Field(description="Short call to action, e.g. 'Shop now'.")] = None,
        text_color: str = "#FFFFFF",
        accent_color: Annotated[str, Field(description="CTA button colour, hex.")] = "#C9A227",
        font_path: Annotated[Optional[str], Field(description="Workspace path of a .ttf/.otf brand font.")] = None,
        output_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Add an exact logo, headline and CTA button to a generated image with Pillow (no AI), so brand text is always spelled right. Writes a new PNG next to the source."""
        try:
            src = safe_path(s, image_path)
            logo = safe_path(s, logo_path) if logo_path else None
            font = safe_path(s, font_path) if font_path else None
        except PathError as e:
            raise ToolError(str(e)) from e
        name = output_name or f"{src.stem}_branded.png"
        dest = src.parent / Path(name).name
        if dest.suffix.lower() != ".png":
            dest = dest.with_suffix(".png")
        brand_overlay(src, dest, logo=logo, logo_position=logo_position, logo_scale=logo_scale,
                      headline=headline, cta=cta, text_color=text_color, accent_color=accent_color,
                      font_path=font)
        preview = make_preview(dest, src.parent / "previews" / f"{dest.stem}.jpg")
        return {"path": str(dest), "preview_path": str(preview),
                "next_step": "Call inspect_asset on preview_path to check placement."}

    return mcp


def run() -> None:
    build().run(show_banner=False)  # stdio, which is what Claude Desktop speaks
