# Blueprint review (2026-11-26)

The design started from an AI-written blueprint ("Local Claude Desktop MCP Connector for Unsloth
Studio on 8GB VRAM / 16GB RAM Windows Hardware"). Its claims were checked against the Unsloth source
(`unslothai/unsloth` main at commit `8ec51a0`, 2026-11-25) and public sources. unsloth.ai and
huggingface.co could not be reached from the build environment, so model-card details are marked.

## What holds

| Claim | Evidence |
|---|---|
| Studio serves on `127.0.0.1:8888` with `Authorization: Bearer sk-unsloth-...` keys from Settings > API | `studio/MCP.md` |
| `unsloth mcp add` exists for coding agents | It supports `claude-code`, `codex`, `cursor`, `generic`. Claude Desktop is not a target. |
| The named models are in Studio's catalog | `frontend/.../model-catalog.ts`: FLUX.3 Image Klein (`unsloth/flux-3-image-klein-GGUF`), Z-Image-Turbo, Qwen-Image 2.1, MOSS-Image, Wan 2.2 TI2V 5B (`unsloth/Wan2.2-TI2V-5B-GGUF`), LTX 2.5, MiniMax H3, Cosmos3-Edge |
| LTX 2.5 and MiniMax H3 do not fit 8 GB / 16 GB | Studio's own fit tiers start at 24 GB VRAM (LTX 2.5) and 30 GB VRAM + 80 GB RAM (MiniMax H3) |
| Claude Desktop cuts MCP calls off at about 4 minutes on Windows | anthropics/claude-code#65643 (Desktop 1.11187.x, 2026) |
| FLUX.3 Image Klein: free commercial use under US$5M revenue | VentureBeat, 2026-10-15, "FLUX Kommunity License". BFL's own page says the Hugging Face model card's license controls, so read it before commercial use. |
| Wan 2.2 TI2V 5B and Z-Image-Turbo are Apache-2.0 | Upstream releases; model cards not re-read from here |

## What does not hold, or was missed

1. **Studio already has its own MCP server** at `/mcp/` with `generate_image` (text-to-image, edit,
   reference, outpaint, upscale), `generate_video` (async, Studio-side queue), `get_job` with
   `wait_s`, `load_model` (reports what it evicted), `plan_load` (fit and download preview),
   `unload_model` and `cancel`. Most of the blueprint's REST wrapper, eviction protocol and
   polling logic duplicates it. This connector calls Studio's MCP tools instead of its raw routes,
   which also protects it from route changes between Studio releases.
2. **The "no edit route" gap is moot**: edits go through `generate_image(workflow="edit")`.
3. **Studio's MCP is off by default.** It must be turned on in Settings > Agents > Allow agent
   connections, which the blueprint never mentions.
4. **Wan 2.2 TI2V 5B is a 720p model** in Studio's catalog. Rather than hard-coding 832x480, the
   connector picks the smallest of Studio's own `size_presets` for the chosen aspect.
5. **Not verified, not relied on**: the GGUF quant names (UD-Q4_K_XL etc.), the RTX 4060 timings,
   the specific Unsloth issue numbers (#8309, #16436, #9130, #13781, #8187) and the Claude Desktop
   "text hidden next to an image" bug (#1173). The connector still keeps `inspect_asset`
   image-only, which costs nothing.

## Deferred from the blueprint

- `sd-cli.exe` fallback renderer: Studio already ships stable-diffusion.cpp; revisit only if real
  runs show crashes.
- Brand-kit JSON files, multi-clip stitching and 720p upscaling with ffmpeg.
- `aiosqlite`: the stdlib `sqlite3` is enough for one worker.
