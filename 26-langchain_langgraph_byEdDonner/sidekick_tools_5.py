"""Custom tools and MCP configuration for the Learning Sidekick."""

import os
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv(override=True)


@tool
def get_current_datetime() -> str:
    """Return the current local date and time, including the timezone."""
    return datetime.now().astimezone().isoformat()


@tool
def send_push_notification(message: str) -> str:
    """Send a push notification to the user's phone using Pushover.

    This tool is protected by HumanInTheLoopMiddleware. The user must approve
    the action before the notification is sent.
    """
    token = os.getenv("PUSHOVER_TOKEN")
    user = os.getenv("PUSHOVER_USER")

    if not token or not user:
        return (
            "Pushover is not configured. No notification was sent. "
            "Set PUSHOVER_TOKEN and PUSHOVER_USER in your .env file."
        )

    response = requests.post(
        "https://api.pushover.net/1/messages.json",
        data={"token": token, "user": user, "message": message},
        timeout=20,
    )
    response.raise_for_status()
    return "Push notification sent successfully."


def build_mcp_connections(sandbox_dir: str, enable_browser: bool = False) -> dict:
    """Build MCP stdio server configurations.

    Filesystem MCP is always enabled and restricted to sandbox_dir.
    Playwright MCP is optional because it exposes many browser tools.
    """
    connections = {
        "filesystem": {
            "transport": "stdio",
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-filesystem",
                str(Path(sandbox_dir).resolve()),
            ],
        }
    }

    if enable_browser:
        connections["playwright"] = {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@playwright/mcp@latest", "--isolated"],
        }

    return connections


def build_local_tools():
    """Return the small set of tools written specifically for this project."""
    tools = [get_current_datetime, send_push_notification]

    # Optional tools from the course's sidekick_tools.py.
    # They are loaded only when the optional dependencies / API key exist.
    try:
        import wikipedia
        from langchain_community.tools import WikipediaQueryRun
        from langchain_community.utilities import WikipediaAPIWrapper

        wikipedia.set_user_agent("learning-sidekick/1.0")
        tools.append(
            WikipediaQueryRun(
                api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=4000)
            )
        )
    except ImportError:
        pass

    if os.getenv("SERPER_API_KEY"):
        try:
            from langchain_community.tools import GoogleSerperRun
            from langchain_community.utilities import GoogleSerperAPIWrapper

            tools.append(GoogleSerperRun(api_wrapper=GoogleSerperAPIWrapper()))
        except ImportError:
            pass

    return tools
