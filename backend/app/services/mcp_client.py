"""
ProvAI AutoML — Official MCP Python SDK Client (Streamable HTTP transport).

Provides genuine MCP client-server communication against the local MCP server
when reachable, with strict timeouts and explicit unavailable reporting so the
FastAPI orchestrator can fall back transparently to `deterministic_service`.
"""

from __future__ import annotations

import asyncio
import json
import socket
from typing import Any
from urllib.parse import urlparse

from ..core.config import settings


def _is_mcp_port_open(url: str, timeout: float = 0.5) -> bool:
    try:
        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_mcp_server_health(url: str | None = None, timeout_sec: float = 2.0) -> dict[str, Any]:
    """Performs genuine MCP SDK initialize + list_tools verification (not TCP-port check alone)."""
    target = url or settings.mcp_server_url
    if not _is_mcp_port_open(target):
        return {
            "url": target,
            "reachable": False,
            "protocol_initialized": False,
            "transport": "streamable-http",
            "tool_count": 0,
            "discovered_tools": [],
            "execution_mode": "deterministic_service",
            "error": f"Local MCP server unreachable at {target}",
        }
    try:
        tools = asyncio.run(_discover_tools_async(target, timeout_sec))
        return {
            "url": target,
            "reachable": True,
            "protocol_initialized": True,
            "transport": "streamable-http",
            "tool_count": len(tools),
            "discovered_tools": tools,
            "execution_mode": "mcp_transport",
            "error": "",
        }
    except Exception as exc:
        return {
            "url": target,
            "reachable": True,
            "protocol_initialized": False,
            "transport": "streamable-http",
            "tool_count": 0,
            "discovered_tools": [],
            "execution_mode": "deterministic_service",
            "error": f"MCP protocol handshake failed: {exc}",
        }


async def _discover_tools_async(url: str, timeout_sec: float) -> list[dict[str, Any]]:
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with asyncio.timeout(timeout_sec):
        async with streamable_http_client(url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                resp = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": getattr(t, "inputSchema", None) or {},
                    }
                    for t in resp.tools
                ]


async def _call_tool_async(url: str, tool_name: str, arguments: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with asyncio.timeout(timeout_sec):
        async with streamable_http_client(url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                res = await session.call_tool(tool_name, arguments=arguments)
                if getattr(res, "isError", False):
                    err_text = " ".join(
                        getattr(c, "text", str(c)) for c in (res.content or [])
                    )
                    raise RuntimeError(f"MCP tool error: {err_text}")
                text_parts = [getattr(c, "text", "") for c in (res.content or []) if hasattr(c, "text")]
                raw_text = "\n".join(p for p in text_parts if p).strip()
                try:
                    parsed = json.loads(raw_text) if raw_text else {}
                except json.JSONDecodeError:
                    parsed = {"raw": raw_text}
                return parsed if isinstance(parsed, dict) else {"value": parsed}


def discover_mcp_tools(url: str | None = None, timeout_sec: float = 4.0) -> tuple[bool, list[dict[str, Any]], str]:
    target = url or settings.mcp_server_url
    if not _is_mcp_port_open(target):
        return False, [], f"Local MCP server unreachable at {target}"
    try:
        tools = asyncio.run(_discover_tools_async(target, timeout_sec))
        return True, tools, ""
    except Exception as exc:
        return False, [], str(exc)


def invoke_mcp_tool_remote(
    tool_name: str,
    arguments: dict[str, Any],
    url: str | None = None,
    timeout_sec: float = 15.0,
) -> tuple[bool, dict[str, Any] | None, str]:
    target = url or settings.mcp_server_url
    if not _is_mcp_port_open(target):
        return False, None, f"Local MCP server unreachable at {target}"
    try:
        data = asyncio.run(_call_tool_async(target, tool_name, arguments, timeout_sec))
        return True, data, ""
    except Exception as exc:
        return False, None, str(exc)
