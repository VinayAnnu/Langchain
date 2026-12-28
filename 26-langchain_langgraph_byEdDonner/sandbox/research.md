# LangGraph Checkpointing

## Overview
LangGraph is a framework for building graph‑structured workflows that orchestrate large language models (LLMs).  In a typical LangGraph application, each node in the graph represents a step (e.g., a prompt, a function call, or a decision point).  The framework keeps track of the *state* of the graph – the current node, the values of variables, and the history of interactions.

**Checkpointing** is the mechanism that allows a LangGraph application to persist this state to durable storage so that the workflow can be resumed later, recovered after a crash, or inspected for debugging.  It is analogous to a checkpoint in a database transaction or a save‑point in a long‑running job.

## Why Checkpointing Matters
1. **Fault tolerance** – If the process crashes or the machine is restarted, the graph can be re‑hydrated from the last checkpoint.
2. **Long‑running workflows** – Some LangGraph chains involve many steps or external API calls that may take minutes.  Persisting intermediate results prevents re‑execution of expensive steps.
3. **Debugging & auditing** – Developers can inspect the state at any point, replay steps, or roll back to a previous checkpoint.
4. **Distributed execution** – When nodes are executed on different workers or services, a shared checkpoint store keeps the graph in sync.

## How LangGraph Implements Checkpointing
LangGraph exposes a `CheckpointStore` abstraction.  The store is responsible for serializing and persisting the graph’s state.  The framework ships with several concrete implementations:

| Store | Backend | Typical Use‑Case |
|-------|---------|-----------------|
| `SQLiteCheckpointStore` | SQLite | Local development, small‑scale production |
| `RedisCheckpointStore` | Redis | Distributed workers, in‑memory fast access |
| `PostgresCheckpointStore` | PostgreSQL | Enterprise deployments, ACID guarantees |
| `S3CheckpointStore` | AWS S3 | Durable, cost‑effective storage for large checkpoints |

### Core API
```python
from langgraph.checkpoint import CheckpointStore

# Create a store (e.g., SQLite)
store = SQLiteCheckpointStore("./checkpoints.db")

# Attach to a graph
graph = Graph(..., checkpoint_store=store)

# Run the graph – it will automatically persist state after each node
result = graph.run(input_data)
```

Internally, the store serializes the following components:
1. **Node state** – current node ID, input arguments, and output.
2. **Variable store** – the dictionary of variables that flow through the graph.
3. **Execution history** – a list of executed node IDs with timestamps.
4. **Metadata** – optional user‑defined fields (e.g., request ID, user ID).

The serialization format is JSON by default, but the store can be extended to use binary formats or custom serializers.

### Checkpoint Lifecycle
| Step | Action |
|------|--------|
| **Start** | The graph creates an initial checkpoint before the first node runs. |
| **After Node** | After each node finishes, the store writes a new checkpoint. |
| **On Resume** | The graph reads the latest checkpoint and continues from the stored node. |
| **Manual Override** | Developers can call `store.load_checkpoint(id)` or `store.save_checkpoint(state)` to manage checkpoints explicitly. |

## Example: Resuming a Long‑Running Conversation
```python
from langgraph import Graph, Node
from langgraph.checkpoint import RedisCheckpointStore

store = RedisCheckpointStore(host="localhost", port=6379)

# Define nodes
class AskQuestion(Node):
    def run(self, state):
        # ...
        return state

class Summarize(Node):
    def run(self, state):
        # ...
        return state

# Build graph
graph = Graph(nodes=[AskQuestion(), Summarize()], checkpoint_store=store)

# Run once
graph.run({"question": "What is LangGraph?"})

# Later, resume
graph.run({"question": "Continue"})  # will pick up from last checkpoint
```

## Best Practices
1. **Choose the right backend** – For local dev, SQLite is fine.  For production with multiple workers, Redis or Postgres is recommended.
2. **Keep checkpoints small** – Store only necessary data.  Avoid serializing large LLM outputs unless needed.
3. **Version your schema** – If you change the graph structure, maintain backward compatibility or provide migration scripts.
4. **Secure the store** – Use encryption at rest and secure access controls, especially when storing sensitive user data.
5. **Test resume logic** – Simulate crashes and verify that the graph resumes correctly.

## Limitations & Caveats
- **Atomicity** – The current checkpoint store writes are not fully transactional.  A crash during a write may leave a partially updated checkpoint.
- **Performance** – Writing after every node can add overhead.  Some stores allow batching or checkpoint intervals.
- **Storage cost** – For very large graphs or many checkpoints, storage can grow quickly.  Consider pruning old checkpoints.
- **Custom serialization** – If you use complex objects (e.g., custom classes), you may need to implement `to_dict`/`from_dict` methods.

## Further Reading
- LangGraph documentation: https://langgraph.org/docs/checkpointing
- LangChain LangGraph GitHub repo: https://github.com/langchain-ai/langgraph
- Example projects using RedisCheckpointStore: https://github.com/langchain-ai/langgraph/tree/main/examples

---

*Prepared by Learning Sidekick – 2026‑12‑16*