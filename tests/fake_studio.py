"""An in-memory stand-in for Unsloth Studio's MCP server, shaped like its real tool results."""

from __future__ import annotations

import io
import subprocess
import shutil
from typing import Any, Optional

from fastmcp import FastMCP
from PIL import Image


def png_bytes(w: int, h: int, color=(180, 120, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def mp4_bytes() -> bytes:
    ff = shutil.which("ffmpeg")
    if not ff:
        return b"\x00\x00\x00\x18ftypmp42"
    out = subprocess.run(
        [ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x832:rate=16:duration=2",
         "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "-"],
        capture_output=True, check=True,
    )
    return out.stdout


class FakeStudio:
    def __init__(self, video_polls_until_done: int = 2, slow_load_polls: int = 0):
        self.files: dict[str, bytes] = {}
        self.calls: list[tuple[str, dict]] = []
        self.image_model: Optional[str] = None
        self.video_model: Optional[str] = None
        self.videos: dict[str, dict] = {}
        self.polls_needed = video_polls_until_done
        # >0: load_model returns "loading" + job_id, then get_job(kind="load") reports
        # "running" (load=None) this many times before "completed", like real Studio.
        self.slow_load_polls = slow_load_polls
        self.loads: dict[str, dict] = {}
        self.mcp = self._build()

    def _log(self, name: str, **kw: Any) -> None:
        self.calls.append((name, {k: v for k, v in kw.items() if v is not None}))

    def _build(self) -> FastMCP:
        m = FastMCP("fake-unsloth-studio")
        fs = self

        @m.tool
        def studio_status() -> dict:
            fs._log("studio_status")
            return {
                "chat": {"loaded": []},
                "image": {"loaded": fs.image_model is not None, "model": fs.image_model,
                          "dimension_multiple": 16, "generation_defaults": {"steps": 16, "guidance": 1.0}},
                "video": {"loaded": fs.video_model is not None, "model": fs.video_model,
                          "size_presets": ["1280x704", "704x1280", "832x480", "480x832", "640x640"]},
                "hardware": {"available": True, "devices": []},
            }

        @m.tool
        def list_models(kind: Optional[str] = None, source: Optional[str] = None) -> dict:
            fs._log("list_models")
            return {"models": [{"id": "unsloth/flux-3-image-klein-GGUF", "kind": "image"}]}

        @m.tool
        def plan_load(model: str, kind: Optional[str] = None) -> dict:
            fs._log("plan_load", model=model, kind=kind)
            return {"model": model, "kind": kind, "est_gpu_bytes": 5 * 1024**3, "would_refuse": False}

        @m.tool
        def load_model(model: str, kind: Optional[str] = None, wait_s: int = 240) -> dict:
            fs._log("load_model", model=model, kind=kind)
            if fs.slow_load_polls:
                lid = f"load{len(fs.loads)}"
                fs.loads[lid] = {"model": model, "kind": kind, "polls": 0}
                return {"kind": kind, "model": model, "loaded": False, "status": "loading", "job_id": lid}
            if kind == "image":
                fs.image_model = model
            else:
                fs.video_model = model
            return {"kind": kind, "model": model, "loaded": True, "status": "loaded"}

        @m.tool
        def unload_model(kind: str) -> dict:
            fs._log("unload_model", kind=kind)
            if kind == "image":
                fs.image_model = None
            if kind == "video":
                fs.video_model = None
            return {"kind": kind, "unloaded": True}

        @m.tool
        def generate_image(prompt: str, width: Optional[int] = None, height: Optional[int] = None,
                           seed: Optional[int] = None, seeds: Optional[list[int]] = None,
                           negative_prompt: Optional[str] = None, steps: Optional[int] = None,
                           guidance: Optional[float] = None, init_image: Optional[dict] = None,
                           reference_images: Optional[list[dict]] = None, workflow: Optional[str] = None,
                           strength: Optional[float] = None, return_media: str = "inline") -> dict:
            fs._log("generate_image", prompt=prompt, width=width, height=height, seed=seed, seeds=seeds,
                    init_image=init_image, workflow=workflow, reference_images=reference_images)
            if not fs.image_model:
                raise ValueError("No image model loaded")
            w, h = width or 1024, height or 1024
            out = []
            for i, sd in enumerate(seeds or [seed if seed is not None else 42]):
                iid = f"img{len(fs.files)}"
                fs.files[iid] = png_bytes(w, h)
                out.append({"id": iid, "url": f"/api/images/{iid}", "download_url": f"fake://{iid}",
                            "width": w, "height": h, "seed": sd})
            return {"images": out}

        @m.tool
        def generate_video(prompt: str, size: Optional[str] = None, num_frames: Optional[int] = None,
                           seconds: Optional[float] = None, seed: Optional[int] = None,
                           first_frame: Optional[dict] = None, last_frame: Optional[dict] = None,
                           negative_prompt: Optional[str] = None, steps: Optional[int] = None,
                           fps: Optional[int] = None, model: Optional[str] = None) -> dict:
            fs._log("generate_video", prompt=prompt, size=size, num_frames=num_frames, first_frame=first_frame)
            vid = f"vid{len(fs.videos)}"
            fs.videos[vid] = {"polls": 0, "seed": seed or 7, "cancelled": False}
            return {"id": vid, "status": "queued", "progress": 0}

        @m.tool
        def get_job(kind: str, id: Optional[str] = None, wait_s: int = 0, return_media: str = "inline") -> dict:
            fs._log("get_job", kind=kind, id=id)
            if kind == "load":
                ld = fs.loads[id]
                ld["polls"] += 1
                if ld["polls"] <= fs.slow_load_polls:
                    return {"kind": "load", "id": id, "status": "running", "load": None}
                if ld["kind"] == "image":
                    fs.image_model = ld["model"]
                else:
                    fs.video_model = ld["model"]
                return {"kind": "load", "id": id, "status": "completed",
                        "load": {"kind": ld["kind"], "model": ld["model"], "loaded": True, "status": "loaded"}}
            v = fs.videos[id]
            if v["cancelled"]:
                return {"kind": "video", "id": id, "status": "cancelled", "error": "cancelled"}
            v["polls"] += 1
            if v["polls"] < fs.polls_needed:
                return {"kind": "video", "id": id, "status": "in_progress", "progress_percent": 50.0}
            fs.files[id] = mp4_bytes()
            return {"kind": "video", "id": id, "status": "completed", "seed": v["seed"],
                    "video": {"url": f"/v1/videos/{id}/content", "download_url": f"fake://{id}"}}

        @m.tool
        def cancel(kind: str, id: Optional[str] = None) -> dict:
            fs._log("cancel", kind=kind, id=id)
            if id in fs.videos:
                fs.videos[id]["cancelled"] = True
            return {"kind": kind, "cancelled": True}

        return m
