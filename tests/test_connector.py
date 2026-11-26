import json
from pathlib import Path

import pytest
from fastmcp import Client
from PIL import Image

from unsloth_marketing_mcp import hardware, presets, registry
from unsloth_marketing_mcp.config import Settings
from unsloth_marketing_mcp.server import build
from unsloth_marketing_mcp.studio import Studio

from fake_studio import FakeStudio


@pytest.fixture
def env(tmp_path, monkeypatch):
    fake = FakeStudio()

    async def fake_download(self, url, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(fake.files[url.removeprefix("fake://")])
        return dest

    monkeypatch.setattr(Studio, "download", fake_download)
    # Plenty of RAM, a cool 8 GB GPU.
    monkeypatch.setattr(hardware, "read_telemetry", lambda gpu_index=0: hardware.Telemetry(
        gpu_available=True, gpu_name="RTX 4060", vram_total_mb=8188, vram_used_mb=900,
        vram_free_mb=7288, gpu_temp_c=55, ram_total_mb=16000, ram_available_mb=9000))
    s = Settings(workspace=tmp_path / "ws", api_key="sk-unsloth-test", min_free_ram_mb=6144)
    s.workspace.mkdir()
    server = build(s, fake.mcp)
    return fake, s, server


def sc(r):
    return r.structured_content


async def test_check_reports_studio_and_hardware(env):
    fake, s, server = env
    async with Client(server) as c:
        r = sc(await c.call_tool("studio_check", {}))
    assert r["studio"]["reachable"] is True
    assert r["hardware"]["vram_total_mb"] == 8188
    assert r["ready_for_jobs"] is True


async def test_image_job_loads_model_and_writes_files(env):
    fake, s, server = env
    async with Client(server) as c:
        r = sc(await c.call_tool("generate_marketing_image", {
            "prompt": "Olive oil bottle on a riad table, golden hour", "preset": "story", "variants": 2,
            "campaign": "Naim launch"}))
    assert r["status"] == "completed", r
    assert len(r["assets"]) == 2
    a = r["assets"][0]
    assert Path(a["path"]).exists() and Path(a["preview_path"]).exists()
    recipe = json.loads(Path(a["recipe_path"]).read_text())
    assert recipe["model_repo"] == "unsloth/flux-3-image-klein-GGUF"
    assert "FLUX Kommunity" in recipe["license"]
    assert Image.open(a["path"]).size == (864, 1536)
    names = [c[0] for c in fake.calls]
    assert names.index("load_model") < names.index("generate_image")
    gen = [c for c in fake.calls if c[0] == "generate_image"][0][1]
    assert len(gen["seeds"]) == 2 and gen["seeds"][1] == gen["seeds"][0] + 1
    assert "naim-launch" in a["path"]


async def test_low_ram_refuses_before_any_gpu_work(env, monkeypatch):
    fake, s, server = env
    monkeypatch.setattr(hardware, "read_telemetry", lambda gpu_index=0: hardware.Telemetry(
        gpu_available=True, vram_total_mb=8188, vram_used_mb=900, vram_free_mb=7288,
        gpu_temp_c=50, ram_total_mb=16000, ram_available_mb=2000))
    async with Client(server) as c:
        r = sc(await c.call_tool("generate_marketing_image", {"prompt": "x"}))
    assert r["status"] == "failed"
    assert "RAM" in r["error"]
    assert not any(c[0] in ("load_model", "generate_image") for c in fake.calls)


async def test_video_runs_in_background_and_evicts_image_model(env):
    fake, s, server = env
    still = s.workspace / "still.png"
    Image.new("RGB", (864, 1536), (10, 90, 40)).save(still)
    fake.image_model = "unsloth/flux-3-image-klein-GGUF"
    async with Client(server) as c:
        r = sc(await c.call_tool("generate_marketing_video", {
            "prompt": "slow push-in, oil pours", "start_image": "still.png", "aspect": "9:16", "num_frames": 121}))
        assert r["status"] in ("queued", "running")
        jid = r["job_id"]
        for _ in range(10):
            r = sc(await c.call_tool("get_job_status", {"job_id": jid, "wait_s": 5}))
            if r["status"] in ("completed", "failed"):
                break
    assert r["status"] == "completed", r
    names = [c[0] for c in fake.calls]
    assert names.index("unload_model") < names.index("load_model") < names.index("generate_video")
    gv = [c for c in fake.calls if c[0] == "generate_video"][0][1]
    assert gv["num_frames"] == 81 and gv["size"] == "480x832"
    assert gv["first_frame"] == {"path": str(still.resolve())}
    assert Path(r["assets"][0]["path"]).stat().st_size > 0
    assert any("Clamped to 81" in w for w in r["warnings"])


async def test_paths_outside_workspace_are_refused(env, tmp_path):
    fake, s, server = env
    outside = tmp_path / "secret.png"
    Image.new("RGB", (10, 10)).save(outside)
    async with Client(server) as c:
        r = await c.call_tool("inspect_asset", {"path": str(outside)}, raise_on_error=False)
    assert r.is_error
    assert "outside the allowed folders" in r.content[0].text


async def test_inspect_and_overlay(env):
    fake, s, server = env
    img = s.workspace / "hero.png"
    Image.new("RGB", (1024, 1024), (40, 80, 30)).save(img)
    logo = s.workspace / "logo.png"
    Image.new("RGBA", (300, 120), (255, 215, 0, 255)).save(logo)
    async with Client(server) as c:
        r = await c.call_tool("inspect_asset", {"path": "hero.png", "max_edge_px": 512})
        assert r.content[0].type == "image" and len(r.content) == 1
        o = sc(await c.call_tool("add_brand_overlay", {
            "image_path": "hero.png", "logo_path": "logo.png", "headline": "Qualité Naturelle et Pureté Authentique",
            "cta": "Commander"}))
    out = Image.open(o["path"])
    assert out.size == (1024, 1024)
    assert out.getpixel((1024 - 60, 60)) != (40, 80, 30)  # logo landed top-right


async def test_duplicate_submissions_share_a_job(env):
    fake, s, server = env
    fake.polls_needed = 10_000  # keep the first render running
    async with Client(server) as c:
        a = sc(await c.call_tool("generate_marketing_video", {"prompt": "steam rising", "seed": 3}))
        b = sc(await c.call_tool("generate_marketing_video", {"prompt": "steam rising", "seed": 3}))
    assert a["job_id"] == b["job_id"]
    assert "already running" in b["note"]


def test_registry_and_presets():
    assert registry.find("unsloth/Wan2.2-TI2V-5B-GGUF").alias == "wan2.2-ti2v-5b"
    assert registry.find("klein").repo == "unsloth/flux-3-image-klein-GGUF"
    assert all(m["fits_8gb"] != "no" for m in registry.listing("all"))
    assert presets.video_size("9:16", ["1280x704", "704x1280", "480x832", "832x480"]) == "480x832"
    assert presets.clamp_frames(100, False)[0] == 81
    assert presets.clamp_frames(50, False)[0] == 49
    w, h, _ = presets.image_size("custom", 2048, 2048, 16)
    assert (w, h) == (1536, 1536)


def test_admission_rejects_oversized_model():
    t = hardware.Telemetry(gpu_available=True, vram_total_mb=8188, vram_used_mb=500, vram_free_mb=7688,
                           gpu_temp_c=50, ram_total_mb=16000, ram_available_mb=9000)
    a = hardware.admit(need_vram_mb=24000, min_free_ram_mb=6144, vram_buffer_mb=600, max_gpu_temp_c=83,
                       model_already_loaded=False, telemetry=t)
    assert not a.ok and "VRAM" in a.reasons[0]
    hot = hardware.Telemetry(gpu_available=True, vram_total_mb=8188, gpu_temp_c=88, ram_available_mb=9000)
    a = hardware.admit(need_vram_mb=None, min_free_ram_mb=6144, vram_buffer_mb=600, max_gpu_temp_c=83,
                       model_already_loaded=True, telemetry=hot)
    assert not a.ok and a.wait_s > 0


async def test_slow_model_load_is_followed_until_studio_finishes(env):
    fake, s, server = env
    fake.slow_load_polls = 3  # Studio says "running" three times before "completed"
    async with Client(server) as c:
        r = sc(await c.call_tool("generate_marketing_image", {"prompt": "bottle"}))
    assert r["status"] == "completed", r
    load_polls = [c for c in fake.calls if c[0] == "get_job" and c[1].get("kind") == "load"]
    assert len(load_polls) == 4
    names = [c[0] for c in fake.calls]
    assert names.index("generate_image") > max(i for i, n in enumerate(names) if n == "get_job")


async def test_loaded_model_needs_less_free_ram(env, monkeypatch):
    fake, s, server = env
    fake.image_model = "unsloth/flux-3-image-klein-GGUF"
    monkeypatch.setattr(hardware, "read_telemetry", lambda gpu_index=0: hardware.Telemetry(
        gpu_available=True, vram_total_mb=8188, vram_used_mb=6000, vram_free_mb=2188,
        gpu_temp_c=50, ram_total_mb=16000, ram_available_mb=3000))
    async with Client(server) as c:
        r = sc(await c.call_tool("generate_marketing_image", {"prompt": "bottle"}))
    assert r["status"] == "completed", r
    assert not any(c[0] == "load_model" for c in fake.calls)


async def test_video_load_needs_more_free_ram(env, monkeypatch):
    fake, s, server = env
    monkeypatch.setattr(hardware, "read_telemetry", lambda gpu_index=0: hardware.Telemetry(
        gpu_available=True, vram_total_mb=8188, vram_used_mb=900, vram_free_mb=7288,
        gpu_temp_c=50, ram_total_mb=16000, ram_available_mb=7000))  # fine for images, not video
    async with Client(server) as c:
        r = sc(await c.call_tool("generate_marketing_video", {"prompt": "push-in"}))
        r = sc(await c.call_tool("get_job_status", {"job_id": r["job_id"], "wait_s": 10}))
    assert r["status"] == "failed" and "8192 MB" in r["error"]
    assert not any(c[0] == "load_model" for c in fake.calls)
