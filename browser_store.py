"""Remember the user's last file and chat in their own browser.

Everything is saved in the browser's IndexedDB storage, on the user's own device.
Nothing is stored on the server, so the privacy promise stays the same: the server
forgets the data when the session ends, and the browser keeps it until the user
switches "Remember" off.

How it works:
- On a new visit, a tiny invisible component reads the saved file and chat and
  sends them back to Python, which rebuilds the database and the conversation.
- After the user accepts the masking, the file is saved.
- After every answer, the chat is saved.
"""

import base64
import json
import re
import uuid
from io import StringIO

import pandas as pd
import plotly.io as pio
import streamlit as st

# Runs in the browser. It does what Python asks ("ops") once per batch id,
# and answers a "load" with whatever was saved before.
_JS = r"""
const DB_NAME = "ai-data-analyst";
const TABLE = "saved";
const done = window.__aiAnalystDone || (window.__aiAnalystDone = new Set());

function openDb() {
    return new Promise((resolve, reject) => {
        const request = indexedDB.open(DB_NAME, 1);
        request.onupgradeneeded = () => request.result.createObjectStore(TABLE);
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
}

async function use(mode, work) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
        const tx = db.transaction(TABLE, mode);
        const request = work(tx.objectStore(TABLE));
        tx.oncomplete = () => resolve(request ? request.result : undefined);
        tx.onerror = () => reject(tx.error);
    });
}

async function runBatch(batch, setTriggerValue) {
    for (const op of batch.ops) {
        try {
            if (op.op === "save") {
                await use("readwrite", (table) => table.put(op.value, op.name));
            } else if (op.op === "delete") {
                await use("readwrite", (table) => table.delete(op.name));
            } else if (op.op === "clear") {
                await use("readwrite", (table) => table.clear());
            } else if (op.op === "load") {
                const file = await use("readonly", (table) => table.get("file"));
                const chat = await use("readonly", (table) => table.get("chat"));
                setTriggerValue("loaded", { file: file || null, chat: chat || null });
            }
        } catch (error) {
            // Storage can be blocked (private window, full disk). The app must still work.
            console.warn("AI Data Analyst: browser storage failed", error);
            if (op.op === "load") setTriggerValue("loaded", { file: null, chat: null });
        }
    }
}

export default function (component) {
    const { data, setTriggerValue } = component;
    if (!data || !data.id || done.has(data.id)) return;
    done.add(data.id);
    runBatch(data, setTriggerValue);
}
"""

_component = st.components.v2.component("browser_store", js=_JS)


def _noop():
    pass


def _new_batch(ops):
    return {"id": uuid.uuid4().hex, "ops": ops}


def _queue(*ops):
    """Send these ops to the browser on the next run (see sync)."""
    batch = st.session_state.get("browser_batch") or _new_batch([])
    if batch.get("sent"):
        batch = _new_batch([])
    batch["ops"] = [op for op in batch["ops"] if op["op"] != "load"] + list(ops)
    st.session_state.browser_batch = batch
    st.session_state.browser_checked = True  # the user is already working: don't restore over it


def remembering():
    return st.session_state.get("remember", True)


# ---------------------------------------------------------------------------
# Called by the app
# ---------------------------------------------------------------------------

def sync():
    """Mount the component. Returns the saved data once, on a new visit, or None."""
    if not st.session_state.get("browser_checked") and "browser_batch" not in st.session_state:
        st.session_state.browser_batch = _new_batch([{"op": "load"}])

    batch = st.session_state.get("browser_batch")
    data = None
    if batch and not batch.get("sent"):
        data = {"id": batch["id"], "ops": batch["ops"]}
        # A big file is sent to the browser only once. A "load" waits for its answer.
        if not any(op["op"] == "load" for op in batch["ops"]):
            batch["sent"] = True

    result = _component(key="browser_store", data=data, height=0, on_loaded_change=_noop)
    loaded = getattr(result, "loaded", None)
    if not loaded or st.session_state.get("browser_checked"):
        return None
    st.session_state.browser_checked = True
    st.session_state.browser_batch = None
    return unpack(loaded)


def _chat_op(messages, history, store):
    chat = {"messages": pack_messages(messages), "history": pack_history(history, store)}
    return {"op": "save", "name": "chat", "value": chat}


def save_all(file_name, file_bytes, masks, messages, history, store):
    """Save the accepted file, the user's masking choice and the chat (on the next run)."""
    if not remembering():
        return
    _queue(
        {"op": "save", "name": "file", "value": {
            "name": file_name,
            "data": base64.b64encode(file_bytes).decode("ascii"),
            "masks": masks,
        }},
        _chat_op(messages, history, store),
    )


def save_chat(messages, history, store):
    """Save the chat right now (called after each answer, at the end of the run)."""
    if not remembering():
        return
    with st.sidebar:
        _component(key=f"browser_chat_{len(messages)}", data=_new_batch([_chat_op(messages, history, store)]),
                   height=0)


def forget():
    """Delete everything saved in this browser."""
    _queue({"op": "clear"})


# ---------------------------------------------------------------------------
# Turning messages into JSON and back (tables and charts need special care)
# ---------------------------------------------------------------------------

def pack_messages(messages):
    packed = []
    for message in messages:
        message = dict(message)
        if isinstance(message.get("result"), pd.DataFrame):
            message["result"] = message["result"].to_json(orient="split", date_format="iso", default_handler=str)
        if message.get("chart") is not None:
            message["chart"] = message["chart"].to_json()
        packed.append(message)
    return json.dumps(packed, ensure_ascii=False, default=str)


def unpack_messages(text):
    messages = json.loads(text or "[]")
    for message in messages:
        if isinstance(message.get("result"), str):
            message["result"] = pd.read_json(StringIO(message["result"]), orient="split")
        if isinstance(message.get("chart"), str):
            message["chart"] = pio.from_json(message["chart"])
    return messages


def pack_history(history, store):
    """The follow-up memory, with real names: the person codes change on every visit."""
    return json.dumps(
        [{key: store.show_real_text(value) for key, value in turn.items()} for turn in history],
        ensure_ascii=False,
    )


def unpack_history(text, store):
    """Swap the real names back for this visit's codes, so the model never sees them."""
    def to_codes(value):
        for real in sorted(store.code_for, key=len, reverse=True):  # longest first
            value = re.sub(re.escape(real), store.code_for[real], value, flags=re.IGNORECASE)
        return value

    return [{key: to_codes(value) for key, value in turn.items()} for turn in json.loads(text or "[]")]


def unpack(loaded):
    """The browser's answer as Python values, or None if nothing usable was saved."""
    file = loaded.get("file")
    if not file:
        return None
    chat = loaded.get("chat") or {}
    return {
        "file_name": file["name"],
        "file_bytes": base64.b64decode(file["data"]),
        "masks": file.get("masks") or {},
        "messages": chat.get("messages"),
        "history": chat.get("history"),
    }
