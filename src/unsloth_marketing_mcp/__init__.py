"""Claude Desktop connector for Unsloth Studio marketing image and video generation."""

__version__ = "0.1.2"


def main() -> None:
    from .server import run

    run()
