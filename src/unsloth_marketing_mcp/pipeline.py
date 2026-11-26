"""What the job worker does for an image or a video: admit, load, generate, collect, record."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import hardware, registry
from .config import Settings
from .jobs import Job, JobManager
from .presets import video_size
from .media import contact_sheet, make_preview, sha256, write_recipe
from .studio import Studio, StudioError


def _same_model(loaded: Optional[str], wanted: str) -> bool:
    if not loaded:
        return False
    a, b = loaded.strip().lower(), wanted.strip().lower()
    if a == b:
        return True
    ia, ib = registry.find(a), registry.find(b)
    if ia and ib:
        return ia.alias == ib.alias
    strip = lambda s: s.split("/")[-1].removesuffix("-gguf")  # noqa: E731
    return strip(a) == strip(b)


def _slug(text: str, n: int = 32) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return (s[:n].rstrip("-")) or "asset"


class Pipeline:
    def __init__(self, settings: Settings, studio: Studio):
        self.s = settings
        self.studio = studio

    # -- shared steps ---------------------------------------------------------------------
    async def _admit(
        self, job: Job, mgr: JobManager, need_mb: Optional[int], loaded: bool, kind: str = "image"
    ) -> list[str]:
        # A video model on 8 GB streams part of its weights from system RAM, so loading one
        # needs far more free RAM than an image model (measured on an RTX 4060 / 16 GB PC).
        floor = self.s.min_free_ram_mb
        if kind == "video" and not loaded:
            floor = max(floor, self.s.min_free_ram_video_mb)
        for _ in range(8):  # up to ~2 minutes of thermal cool-down
            a = hardware.admit(
                need_vram_mb=need_mb,
                min_free_ram_mb=floor,
                min_free_ram_loaded_mb=self.s.min_free_ram_loaded_mb,
                vram_buffer_mb=self.s.vram_buffer_mb,
                max_gpu_temp_c=self.s.max_gpu_temp_c,
                model_already_loaded=loaded,
            )
            if a.ok:
                return a.warnings
            if a.wait_s:
                mgr.progress(job.id, f"cooling down: {a.reasons[0]}")
                await asyncio.sleep(a.wait_s)
                continue
            raise RuntimeError("Not started: " + " ".join(a.reasons))
        raise RuntimeError("Not started: the GPU stayed too hot. Check cooling and try again.")

    async def _settle_vram(self, before_mb: Optional[int]) -> None:
        """After an unload, give the driver up to 15 s to hand the memory back."""
        if before_mb is None:
            return
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            t = hardware.read_telemetry()
            if t.vram_used_mb is None or t.vram_used_mb < before_mb - 500:
                return
            await asyncio.sleep(0.5)

    async def _ensure_loaded(self, job: Job, mgr: JobManager, kind: str, repo: str, info) -> list[str]:
        status = await self.studio.call("studio_status", timeout=60)
        slot = status.get(kind) or {}
        if slot.get("loaded") and _same_model(slot.get("model"), repo):
            return await self._admit(job, mgr, None, loaded=True)

        # Explicit eviction of the other diffusion slot: on 8 GB an image model and a video
        # model never fit side by side, and Studio's implicit swaps have raced in the past.
        other = "video" if kind == "image" else "image"
        warnings: list[str] = []
        if (status.get(other) or {}).get("loaded"):
            mgr.progress(job.id, f"unloading the {other} model")
            before = hardware.read_telemetry().vram_used_mb
            await self.studio.call("unload_model", {"kind": other}, timeout=120)
            await self._settle_vram(before)

        need_mb = info.est_vram_mb if info else None
        try:
            plan = await self.studio.call("plan_load", {"model": repo, "kind": kind}, timeout=120)
            if plan.get("est_gpu_bytes"):
                need_mb = int(plan["est_gpu_bytes"]) // (1024 * 1024)
            if plan.get("would_refuse"):
                raise RuntimeError(
                    f"Unsloth Studio says {repo} would not fit next to what is loaded. "
                    "Unload the chat model in Studio or pick a smaller model."
                )
            if plan.get("download_bytes"):
                gb = plan["download_bytes"] / 1e9
                warnings.append(f"First use downloads about {gb:.1f} GB; this job waits for it.")
        except StudioError as e:
            warnings.append(f"plan_load unavailable ({e}); using the connector's own estimate.")
        warnings += await self._admit(job, mgr, need_mb, loaded=False, kind=kind)

        mgr.progress(job.id, f"loading {repo}")
        res = await self.studio.call("load_model", {"model": repo, "kind": kind, "wait_s": 240}, timeout=300)
        load_id = res.get("job_id")
        # Studio's get_job(kind="load") reports "queued"/"running" while it works, with load=None,
        # and "completed" plus the LoadResult in "load" at the end. Stop only on a final state.
        while load_id and res.get("status") not in ("loaded", "completed"):
            if res.get("status") in ("failed", "error", "cancelled"):
                raise RuntimeError(res.get("error") or f"Loading {repo} failed ({res.get('status')}).")
            mgr.check_cancel(job.id)
            frac = res.get("fraction")
            pct = res.get("progress_percent") or (round(frac * 100, 1) if frac else None)
            mgr.progress(job.id, f"loading {repo}", pct)
            res = await self.studio.call("get_job", {"kind": "load", "id": load_id, "wait_s": 60}, timeout=120)
        if isinstance(res.get("load"), dict):
            res = res["load"]
        if res.get("loaded") is False:
            raise RuntimeError(res.get("error") or f"Unsloth Studio did not load {repo}.")
        return warnings

    def _out_dir(self, campaign: str) -> Path:
        d = self.s.outputs_dir / _slug(campaign or "default", 48)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _base_recipe(self, job: Job, repo: str) -> dict[str, Any]:
        p = job.params
        info = registry.find(repo)
        recipe = {
            "job_id": job.id,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_repo": repo,
            "license": info.license if info else "unknown",
            "license_note": info.license_note if info else "Check the model card.",
            "params": {k: v for k, v in p.items() if k not in ("_inputs",)},
        }
        hashes = {}
        for path in p.get("_input_paths", []):
            try:
                hashes[path] = sha256(Path(path))
            except OSError:
                pass
        if hashes:
            recipe["input_sha256"] = hashes
        return recipe

    # -- image ----------------------------------------------------------------------------
    async def image(self, job: Job, mgr: JobManager) -> dict[str, Any]:
        p = job.params
        info = registry.find(p["model"])
        warnings = await self._ensure_loaded(job, mgr, "image", p["model"], info)
        mgr.progress(job.id, "generating")
        args: dict[str, Any] = {
            "prompt": p["prompt"],
            "negative_prompt": p.get("negative_prompt"),
            "width": p["width"],
            "height": p["height"],
            "steps": p.get("steps"),
            "guidance": p.get("guidance"),
            "return_media": "link",
        }
        if p.get("seeds"):
            args["seeds"] = p["seeds"]
        elif p.get("seed") is not None:
            args["seed"] = p["seed"]
        inputs = p.get("_inputs") or {}
        if inputs.get("init_image"):
            args["init_image"] = inputs["init_image"]
            args["workflow"] = p.get("workflow")
            args["strength"] = p.get("strength")
            args.pop("width"), args.pop("height")
        if inputs.get("reference_images"):
            args["reference_images"] = inputs["reference_images"]
        res = await self.studio.call("generate_image", args, timeout=900)
        images = res.get("images") or []
        if not images:
            raise RuntimeError("Unsloth Studio returned no images.")

        out = self._out_dir(p.get("campaign", "default"))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        assets = []
        for i, item in enumerate(images):
            mgr.check_cancel(job.id)
            name = f"{stamp}_{_slug(p['prompt'])}_{job.id[-6:]}_{i + 1}"
            master = await self.studio.download(item.get("download_url") or item["url"], out / f"{name}.png")
            preview = make_preview(master, out / "previews" / f"{name}.jpg")
            recipe = self._base_recipe(job, p["model"])
            recipe.update({"studio_image_id": item.get("id"), "seed": item.get("seed"),
                           "width": item.get("width"), "height": item.get("height")})
            rpath = write_recipe(out / f"{name}.recipe.json", recipe)
            assets.append({
                "path": str(master), "preview_path": str(preview), "recipe_path": str(rpath),
                "seed": item.get("seed"), "width": item.get("width"), "height": item.get("height"),
                "studio_image_id": item.get("id"),
            })
        return {"assets": assets, "warnings": warnings + p.get("_notes", [])}

    # -- video ----------------------------------------------------------------------------
    async def video(self, job: Job, mgr: JobManager) -> dict[str, Any]:
        p = job.params
        warnings: list[str] = []
        studio_id = job.get("studio_id")
        if not studio_id:
            info = registry.find(p["model"])
            warnings = await self._ensure_loaded(job, mgr, "video", p["model"], info)
            status = await self.studio.call("studio_status", timeout=60)
            presets = (status.get("video") or {}).get("size_presets") or []
            size = p.get("size") or video_size(p.get("aspect", "9:16"), presets)
            args: dict[str, Any] = {
                "prompt": p["prompt"],
                "negative_prompt": p.get("negative_prompt"),
                "size": size,
                "seed": p.get("seed"),
                "steps": p.get("steps"),
                "fps": p.get("fps"),
            }
            if p.get("num_frames"):
                args["num_frames"] = p["num_frames"]
            elif p.get("seconds"):
                args["seconds"] = p["seconds"]
            inputs = p.get("_inputs") or {}
            if inputs.get("first_frame"):
                args["first_frame"] = inputs["first_frame"]
            if inputs.get("last_frame"):
                args["last_frame"] = inputs["last_frame"]
            mgr.progress(job.id, "submitting to Unsloth Studio")
            ref = await self.studio.call("generate_video", args, timeout=180)
            studio_id = ref.get("id")
            if not studio_id:
                raise RuntimeError("Unsloth Studio did not return a video id.")
            mgr.progress(job.id, "rendering", ref.get("progress_percent"), studio_id=studio_id)
            p = {**p, "size": size}
            mgr.store.update(job.id, params=json.dumps(p))

        last: dict[str, Any] = {}
        while True:
            if job.id in mgr._cancel_requested:
                try:
                    await self.studio.call("cancel", {"kind": "video", "id": studio_id}, timeout=60)
                finally:
                    mgr.check_cancel(job.id)
            last = await self.studio.call(
                "get_job", {"kind": "video", "id": studio_id, "wait_s": 30, "return_media": "link"}, timeout=90
            )
            st = last.get("status")
            if st == "completed":
                break
            if st in ("failed", "cancelled", "error"):
                if st == "cancelled":
                    mgr.check_cancel(job.id)
                raise RuntimeError(last.get("error") or f"Video job {st}.")
            stage = "queued in Studio" if st == "queued" else "rendering"
            if last.get("queue_position"):
                stage += f" (position {last['queue_position']})"
            mgr.progress(job.id, stage, last.get("progress_percent"))

        video = last.get("video") or {}
        url = video.get("download_url") or video.get("url") or f"/v1/videos/{studio_id}/content"
        out = self._out_dir(p.get("campaign", "default"))
        name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{_slug(p['prompt'])}_{job.id[-6:]}"
        mgr.progress(job.id, "downloading", 99.0)
        master = await self.studio.download(url, out / f"{name}.mp4")
        sheet = contact_sheet(master, out / "previews" / f"{name}_sheet.jpg")
        if sheet is None:
            warnings.append("ffmpeg not found, so no contact sheet was made. Install ffmpeg to let Claude review motion.")
        recipe = self._base_recipe(job, p["model"])
        recipe.update({"studio_video_id": studio_id, "seed": last.get("seed")})
        rpath = write_recipe(out / f"{name}.recipe.json", recipe)
        return {
            "assets": [{
                "path": str(master), "preview_path": str(sheet) if sheet else None,
                "recipe_path": str(rpath), "seed": last.get("seed"), "studio_video_id": studio_id,
            }],
            "warnings": warnings + p.get("_notes", []),
        }
