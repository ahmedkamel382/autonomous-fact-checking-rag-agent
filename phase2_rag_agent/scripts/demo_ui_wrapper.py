"""Streamlit wrapper for the LOCAL DEMO. The frozen exported app.py is executed UNCHANGED.

Why: app.py starts every browser session on the same default thread "demo-thread-001", and the API
stores checkpoints in demo_bundle/state_db/checkpoints.sqlite. So every demo session, even across
restarts, would write into one LangGraph thread, and the page history mixes threads.
This wrapper only pre-sets st.session_state["thread_id"] to a fresh ID per browser session (app.py
keeps an existing value) and adds a sidebar button that starts a new thread and clears the page
history through a callback, which runs before app.py draws its widgets.

Run (demo_control.py does this):  streamlit run demo_ui_wrapper.py   with env PHASE2_EXPORT_DIR=<demo_bundle\\export>
LOCAL DEMONSTRATION ONLY - not official evaluation.
"""
import datetime
import os
import uuid
from pathlib import Path

import streamlit as st

APP = Path(os.environ.get("PHASE2_EXPORT_DIR", Path(__file__).resolve().parent / "demo_bundle" / "export")) / "app.py"
BANNER = "LOCAL DEMONSTRATION ONLY - not official evaluation"


def new_thread_id() -> str:
    return "demo-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def start_new_thread() -> None:
    st.session_state["thread_id"] = new_thread_id()
    st.session_state["history"] = []


if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = new_thread_id()

# Execute the frozen app exactly as exported (no source change).
exec(compile(APP.read_text(encoding="utf-8"), str(APP), "exec"), {"__name__": "__main__", "__file__": str(APP)})

with st.sidebar:
    st.divider()
    st.warning(BANNER)
    st.button("Start a new thread", on_click=start_new_thread,
              help="New thread ID + empty history. Use this between demo claims that should not share memory.")
    st.caption(f"Current thread: {st.session_state['thread_id']}")
