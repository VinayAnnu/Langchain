
import json
from pathlib import Path
from mcp.server import MCPServer

# Create an MCP SDK v2 server.
mcp = MCPServer("LocalMemory")

# Store the JSON file beside this server script.
MEMORY_FILE = Path(__file__).with_name("memory.json")


def read_memories():
    # The first run starts with an empty memory list.
    if not MEMORY_FILE.exists():
        return []
    return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))


@mcp.tool()
def save_memory(entity: str, observation: str) -> str:
    """Save one observation about a person, project, or topic."""
    memories = read_memories()

    # Keep entity and observation separate for simple filtering.
    memories.append({"entity": entity, "observation": observation})

    MEMORY_FILE.write_text(
        json.dumps(memories, indent=2),
        encoding="utf-8",
    )
    return f"Saved memory about {entity}."


@mcp.tool()
def search_memory(query: str) -> list[dict]:
    """Search saved memories using simple keyword matching."""
    memories = read_memories()
    query_words = query.lower().split()

    # Match query words against entity and observation text.
    return [
        item for item in memories
        if any(
            word in (item["entity"] + " " + item["observation"]).lower()
            for word in query_words
        )
    ][:10]


if __name__ == "__main__":
    # MCP uses stdout for protocol messages; do not print debug output here.
    mcp.run()
