from mcp.server import MCPServer

# Create an MCP server
mcp = MCPServer("LearningCalculator")


# Tool 1: Addition
@mcp.tool()
def add(a: float, b: float) -> float:
    """
    Add two numbers and return the result.
    """
    return a + b


# Tool 2: Multiplication
@mcp.tool()
def multiply(a: float, b: float) -> float:
    """
    Multiply two numbers and return the result.
    """
    return a * b


# Start the MCP server
if __name__ == "__main__":
    mcp.run() ##By default, mcp.run() uses stdio transport.