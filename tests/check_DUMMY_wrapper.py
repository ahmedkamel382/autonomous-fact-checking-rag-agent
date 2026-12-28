"""DUMMY UI test for demo_ui_wrapper.py (no API, no model). Exit 0 = pass."""
import os, sys, json
from pathlib import Path
H = Path(__file__).resolve().parents[1]
os.environ["PHASE2_EXPORT_DIR"] = str(H / "demo_bundle" / "export")
os.environ["PHASE2_API_URL"] = "http://127.0.0.1:9"   # nothing listens: no real request can succeed
from streamlit.testing.v1 import AppTest
res = {}
a = AppTest.from_file(str(H / "demo_ui_wrapper.py"), default_timeout=60).run()
b = AppTest.from_file(str(H / "demo_ui_wrapper.py"), default_timeout=60).run()
ta, tb = a.session_state["thread_id"], b.session_state["thread_id"]
res["no_exception"] = not a.exception and not b.exception
res["fresh_ids_per_session"] = ta.startswith("demo-") and tb.startswith("demo-") and ta != tb and ta != "demo-thread-001"
res["frozen_title_rendered"] = any("Autonomous Self-Reflective" in t.value for t in a.title)
res["banner_shown"] = any("LOCAL DEMONSTRATION ONLY" in w.value for w in a.sidebar.warning)
res["sidebar_input_shows_id"] = a.text_input[0].value == ta
a.session_state["history"] = [{"claim": "DUMMY", "result": {"verdict": "Real", "confidence": 1.0}}]
next(x for x in a.button if x.label == "Start a new thread").click().run()
t2 = a.session_state["thread_id"]
res["new_thread_changes_id"] = t2 != ta and t2.startswith("demo-")
res["new_thread_clears_history"] = a.session_state["history"] == []
res["input_updated_same_run"] = a.text_input[0].value == t2
a.text_input[0].set_value("DUMMY-manual-thread").run()
res["manual_id_kept"] = a.session_state["thread_id"] == "DUMMY-manual-thread"
print(json.dumps(res, indent=1))
ok = all(res.values())
out = H / "_selftest" / "DUMMY_wrapper_checks.json"
out.write_text(json.dumps({"pass": ok, **res}, indent=1), encoding="utf-8")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
