"""Entry point for the Claude Desktop extension (manifest.json runs `uv run src/server.py`)."""

from unsloth_marketing_mcp.server import run

if __name__ == "__main__":
    run()
