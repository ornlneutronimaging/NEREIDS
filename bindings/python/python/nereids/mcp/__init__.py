"""Expose NEREIDS tools through MCP."""


def __getattr__(name):
    if name == "mcp":
        try:
            from .server import mcp
        except ImportError as exc:
            raise AttributeError("Install nereids[mcp] to access the MCP server") from exc
        return mcp
    raise AttributeError(name)


def main():
    """Run the NEREIDS MCP server over stdio."""
    from .server import mcp

    mcp.run()


__all__ = ["mcp", "main"]
