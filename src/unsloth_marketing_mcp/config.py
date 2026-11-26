"""Settings read from the environment (Claude Desktop passes them from the extension's user config)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _paths(raw: str) -> list[Path]:
    return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]


@dataclass
class Settings:
    studio_url: str = "http://127.0.0.1:8888"
    api_key: str = ""
    workspace: Path = field(default_factory=lambda: Path.home() / "UnslothMarketing")
    extra_input_dirs: list[Path] = field(default_factory=list)
    # Admission thresholds for an 8 GB GPU / 16 GB RAM Windows machine.
    min_free_ram_mb: int = 6144  # before a model load
    min_free_ram_loaded_mb: int = 1536  # when the model is already resident
    min_free_ram_video_mb: int = 8192  # before a video model loads (it streams weights from RAM)
    vram_buffer_mb: int = 600
    max_gpu_temp_c: int = 83
    # Longest a tool call blocks before handing back a job id. Claude Desktop cuts calls
    # off at about 4 minutes on Windows; staying under a minute is safe on every client.
    max_tool_wait_s: int = 50

    @property
    def mcp_url(self) -> str:
        return self.studio_url.rstrip("/") + "/mcp/"

    @property
    def studio_is_local(self) -> bool:
        host = self.studio_url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost", "[::1]")

    @property
    def outputs_dir(self) -> Path:
        return self.workspace / "outputs"

    @property
    def state_dir(self) -> Path:
        return self.workspace / ".state"

    def input_roots(self) -> list[Path]:
        return [self.workspace.resolve(), *self.extra_input_dirs]

    @classmethod
    def from_env(cls) -> "Settings":
        workspace = os.environ.get("MARKETING_WORKSPACE", "").strip()
        s = cls(
            studio_url=os.environ.get("UNSLOTH_STUDIO_URL", "").strip() or cls.studio_url,
            api_key=os.environ.get("UNSLOTH_API_KEY", "").strip(),
            extra_input_dirs=_paths(os.environ.get("MARKETING_INPUT_DIRS", "")),
            min_free_ram_mb=_int("MIN_FREE_RAM_MB", cls.min_free_ram_mb),
            min_free_ram_loaded_mb=_int("MIN_FREE_RAM_LOADED_MB", cls.min_free_ram_loaded_mb),
            min_free_ram_video_mb=_int("MIN_FREE_RAM_VIDEO_MB", cls.min_free_ram_video_mb),
            vram_buffer_mb=_int("VRAM_BUFFER_MB", cls.vram_buffer_mb),
            max_gpu_temp_c=_int("MAX_GPU_TEMP_C", cls.max_gpu_temp_c),
            max_tool_wait_s=max(5, min(_int("MAX_TOOL_WAIT_S", cls.max_tool_wait_s), 200)),
        )
        if workspace:
            s.workspace = Path(workspace).expanduser()
        s.workspace = s.workspace.resolve()
        return s
