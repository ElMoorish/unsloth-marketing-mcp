"""Thin client for Unsloth Studio's own MCP server at <studio>/mcp/.

Going through Studio's MCP tools (rather than its raw REST routes) keeps this connector working
across Studio releases: Studio owns model loading, eviction, its video queue and progress.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from fastmcp import Client

from .config import Settings

SETUP_HINT = (
    "In Unsloth Studio open Settings > Agents and turn on 'Allow agent connections', "
    "then create a full-access key in Settings > API (not an inference-only key)."
)


class StudioError(RuntimeError):
    pass


def _explain(e: BaseException, s: Settings) -> str:
    text = f"{type(e).__name__}: {e}"
    low = text.lower()
    if any(k in low for k in ("connecterror", "connection refused", "all connection attempts failed", "connect call failed")):
        return f"Unsloth Studio is not reachable at {s.studio_url}. Start Studio (unsloth studio -p 8888) and try again."
    if "401" in low or "unauthorized" in low:
        return f"Unsloth Studio refused the API key. {SETUP_HINT}"
    if "404" in low:
        return f"Unsloth Studio's MCP server is off or missing at {s.mcp_url}. {SETUP_HINT}"
    if "403" in low:
        return f"Unsloth Studio refused the request (403). {SETUP_HINT}"
    return text


class Studio:
    def __init__(self, settings: Settings, transport: Any = None):
        self.settings = settings
        self._transport = transport  # tests pass an in-memory FastMCP server

    def _client(self, timeout: float) -> Client:
        if self._transport is not None:
            return Client(self._transport, timeout=timeout)
        if not self.settings.api_key:
            raise StudioError(f"No Unsloth Studio API key is set. {SETUP_HINT}")
        return Client(self.settings.mcp_url, auth=self.settings.api_key, timeout=timeout)

    async def call(self, tool: str, args: Optional[dict[str, Any]] = None, timeout: float = 600) -> dict[str, Any]:
        args = {k: v for k, v in (args or {}).items() if v is not None}
        try:
            async with self._client(timeout) as c:
                r = await c.call_tool(tool, args)
        except StudioError:
            raise
        except Exception as e:
            raise StudioError(_explain(e, self.settings)) from e
        data = r.structured_content
        if isinstance(data, dict) and set(data) == {"result"} and isinstance(data["result"], dict):
            data = data["result"]
        return data if isinstance(data, dict) else {"value": data}

    async def ping(self) -> dict[str, Any]:
        return await self.call("studio_status", timeout=30)

    async def download(self, url: str, dest: Path) -> Path:
        if url.startswith("/"):
            url = self.settings.studio_url.rstrip("/") + url
        headers = {}
        if self.settings.api_key and urlparse(url).netloc == urlparse(self.settings.studio_url).netloc:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=300), follow_redirects=True) as http:
                async with http.stream("GET", url, headers=headers) as resp:
                    resp.raise_for_status()
                    with tmp.open("wb") as f:
                        async for chunk in resp.aiter_bytes(1 << 20):
                            f.write(chunk)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise StudioError(f"Could not download {url}: {_explain(e, self.settings)}") from e
        tmp.replace(dest)
        return dest
