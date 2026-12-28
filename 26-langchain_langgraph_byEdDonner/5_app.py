"""Streamlit UI for the Learning Sidekick."""

import asyncio
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from sidekick_5 import LearningSidekick

load_dotenv(override=True)

st.set_page_config(
    page_title="Learning Sidekick",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 Learning Sidekick")
st.caption(
    "A small LangChain agent that combines custom tools, middleware, MCP, "
    "conversation memory, and human approval."
)

with st.sidebar:
    st.header("Configuration")
    model_name = st.selectbox(
        "Groq model",
        options=[
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
        ],
        index=0, ##index=0 means the first model is selected by default.
    )
    enable_browser = st.checkbox(
        "Enable Playwright browser MCP",
        value=False,
        help="Filesystem MCP is always enabled. Browser MCP starts a real browser and adds more tools.",
    )
    success_criteria = st.text_area(
        "Success criteria (optional)",
        placeholder="Example: Save a short summary to research.md with three sources.",
        height=100,
    )
    st.caption("The filesystem MCP server is restricted to the project's sandbox/ folder.")
    if st.button("Reset conversation", use_container_width=True):
        for key in ("sidekick", "sidekick_signature", "chat_history", "pending_text"):
            st.session_state.pop(key, None)
        st.rerun()

signature = (model_name, enable_browser)
if (
    "sidekick" not in st.session_state
    or st.session_state.get("sidekick_signature") != signature
):
    st.session_state.sidekick = LearningSidekick(
        model_name=model_name,
        sandbox_dir=Path(__file__).parent / "sandbox",
        enable_browser=enable_browser,
    )
    st.session_state.sidekick_signature = signature
    st.session_state.chat_history = []
    st.session_state.pending_text = ""

sidekick = st.session_state.sidekick

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]): ##Creates a chat message container.
        st.markdown(item["content"])

if sidekick.todos:
    with st.expander("Agent plan / TODO list", expanded=True):
        for todo in sidekick.todos:
            status = todo.get("status", "pending")
            content = todo.get("content", str(todo))
            st.write(f"- **{status}** — {content}")

if sidekick.pending_actions:
    st.warning("The agent paused because an action needs your approval.")
    for action in sidekick.pending_actions:
        st.write(action.get("description", str(action)))

    approve_col, reject_col = st.columns(2)     ##Creates two equal-width columns.The first will contain the approval button, and the second will contain the rejection button.
    with approve_col:
        if st.button("Approve action", type="primary", use_container_width=True):
            try:
                with st.spinner("Resuming agent..."):
                    result = asyncio.run(sidekick.resume("approve"))
                if result.get("__interrupt__"):
                    st.session_state.pending_text = "Another action needs approval."
                else:
                    final_text = result["messages"][-1].content
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": str(final_text)}
                    )
                    st.session_state.pending_text = ""
                st.rerun()
            except Exception as exc:
                st.error(f"Could not resume the agent: {exc}")

    with reject_col:
        if st.button("Reject action", use_container_width=True):
            try:
                with st.spinner("Returning rejection to agent..."):
                    result = asyncio.run(sidekick.resume("reject"))
                if result.get("__interrupt__"):
                    st.session_state.pending_text = "Another action needs approval."
                else:
                    final_text = result["messages"][-1].content
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": str(final_text)}
                    )
                    st.session_state.pending_text = ""
                st.rerun()
            except Exception as exc:
                st.error(f"Could not resume the agent: {exc}")

if st.session_state.pending_text:
    st.info(st.session_state.pending_text)

prompt = st.chat_input("Ask Sidekick to research, browse, or create a file...")
if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"): ##Creates a chat container for the assistant's response.
        try:
            with st.spinner("Sidekick is working..."):
                result = asyncio.run(
                    sidekick.run_turn(
                        prompt,
                        success_criteria=success_criteria,
                    )
                )

            if result.get("__interrupt__"):
                st.warning("Approval is required before the pending action can run.")
                for action in sidekick.pending_actions:
                    st.write(action.get("description", str(action)))
                st.session_state.pending_text = "Approve or reject the pending action above."
                st.rerun()
            else:
                final_text = result["messages"][-1].content
                st.markdown(str(final_text))
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": str(final_text)}
                )

        except Exception as exc:
            st.error(f"Agent execution failed: {exc}")
            st.exception(exc)
