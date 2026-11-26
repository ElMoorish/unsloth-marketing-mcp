"""GPU and RAM telemetry (nvidia-ml-py + psutil) and the admission gate run before GPU work."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Optional

import psutil

MB = 1024 * 1024

_nvml_lock = threading.Lock()
_nvml_state: dict[str, Any] = {"ready": None, "error": None}


def _nvml():
    """Import and initialise NVML once; None when there is no NVIDIA driver."""
    with _nvml_lock:
        if _nvml_state["ready"] is False:
            return None
        try:
            import pynvml  # provided by the nvidia-ml-py package

            if not _nvml_state["ready"]:
                pynvml.nvmlInit()
                _nvml_state["ready"] = True
            return pynvml
        except Exception as e:  # no driver, no nvml.dll, AMD/Intel GPU, CI
            _nvml_state["ready"] = False
            _nvml_state["error"] = f"{type(e).__name__}: {e}"
            return None


@dataclass
class Telemetry:
    gpu_available: bool
    gpu_name: Optional[str] = None
    vram_total_mb: Optional[int] = None
    vram_used_mb: Optional[int] = None
    vram_free_mb: Optional[int] = None
    gpu_temp_c: Optional[int] = None
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    note: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def read_telemetry(gpu_index: int = 0) -> Telemetry:
    ram = psutil.virtual_memory()
    t = Telemetry(
        gpu_available=False,
        ram_total_mb=ram.total // MB,
        ram_available_mb=ram.available // MB,
    )
    nv = _nvml()
    if nv is None:
        t.note = "NVML unavailable, GPU checks skipped" + (
            f" ({_nvml_state['error']})" if _nvml_state["error"] else ""
        )
        return t
    try:
        h = nv.nvmlDeviceGetHandleByIndex(gpu_index)
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        name = nv.nvmlDeviceGetName(h)
        t.gpu_available = True
        t.gpu_name = name.decode() if isinstance(name, bytes) else str(name)
        t.vram_total_mb = mem.total // MB
        t.vram_used_mb = mem.used // MB
        t.vram_free_mb = mem.free // MB
        t.gpu_temp_c = int(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
    except Exception as e:
        t.note = f"NVML query failed: {type(e).__name__}: {e}"
    return t


@dataclass
class Admission:
    ok: bool
    reasons: list[str]
    warnings: list[str]
    telemetry: Telemetry
    wait_s: float = 0.0  # >0: too hot, retry after this many seconds

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "retry_after_s": self.wait_s or None,
            "telemetry": self.telemetry.as_dict(),
        }


def admit(
    *,
    need_vram_mb: Optional[int],
    min_free_ram_mb: int,
    vram_buffer_mb: int,
    min_free_ram_loaded_mb: Optional[int] = None,
    max_gpu_temp_c: int,
    model_already_loaded: bool,
    telemetry: Optional[Telemetry] = None,
) -> Admission:
    """Decide whether a job may start now.

    The model's VRAM need is compared with the card's total (Studio evicts other models when it
    loads), and free VRAM is checked only when the model is already resident, to catch another
    app (a game, a browser, a second AI tool) holding the card.
    """
    t = telemetry or read_telemetry()
    reasons: list[str] = []
    warnings: list[str] = []
    wait_s = 0.0
    # Loading a model needs headroom for weights and text encoders passing through RAM. Once the
    # model is resident, generating needs far less, so a smaller floor applies.
    need_ram = min_free_ram_mb
    if model_already_loaded and min_free_ram_loaded_mb is not None:
        need_ram = min(min_free_ram_mb, min_free_ram_loaded_mb)
    if t.ram_available_mb < need_ram:
        reasons.append(
            f"Only {t.ram_available_mb} MB of system RAM is free; this job needs {need_ram} MB. "
            "Close memory-heavy apps (browsers, editors, games) and try again."
        )
    if t.gpu_available:
        if t.gpu_temp_c is not None and t.gpu_temp_c >= max_gpu_temp_c:
            wait_s = 15.0
            reasons.append(f"GPU is at {t.gpu_temp_c} °C (limit {max_gpu_temp_c} °C); let it cool down.")
        if need_vram_mb and t.vram_total_mb:
            budget = t.vram_total_mb - vram_buffer_mb
            if need_vram_mb > budget:
                reasons.append(
                    f"The model needs about {need_vram_mb} MB of VRAM; this card has {t.vram_total_mb} MB "
                    f"(with a {vram_buffer_mb} MB safety buffer). Pick a smaller model or quant."
                )
        if model_already_loaded and t.vram_free_mb is not None and t.vram_free_mb < vram_buffer_mb:
            warnings.append(
                f"Only {t.vram_free_mb} MB of VRAM is free with the model loaded; another app may be "
                "using the GPU, which can make Windows spill into slow shared memory."
            )
    elif t.note:
        warnings.append(t.note)
    return Admission(ok=not reasons, reasons=reasons, warnings=warnings, telemetry=t, wait_s=wait_s)
