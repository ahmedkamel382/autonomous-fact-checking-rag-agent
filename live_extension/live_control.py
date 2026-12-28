"""Start / stop / check the v2.6-demo live services (Windows laptop, no admin, no global changes).

  python live_control.py start   -> portable Ollama (if not already up), live API :8001, live UI :8502
  python live_control.py start --no-internet -> same, but all web traffic goes to a dead address (offline rehearsal)
  python live_control.py stop    -> stops ONLY the processes this script started (PIDs in logs/live_pids.json)
  python live_control.py status
The frozen demo (:8000 / :8501) must be stopped first, so the two never share the 8 GB GPU.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import live_config as C

PID_FILE = C.LOG_DIR / "live_pids.json"
# Local health checks must never go through a network proxy (campus Wi-Fi, HTTP_PROXY).
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_http(url: str, seconds: int, proc: Optional[subprocess.Popen] = None) -> bool:
    """Wait for HTTP 200. Gives up at once if the process we started has already exited."""
    end = time.time() + seconds
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with LOCAL.open(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def find_ollama(kit: Path) -> Path:
    hits = sorted((kit / "tools" / "ollama").rglob("ollama.exe")) or sorted((kit / "tools" / "ollama").rglob("ollama"))
    if not hits:
        raise FileNotFoundError("Portable Ollama not found under <kit>/tools/ollama")
    return hits[0]


def spawn(cmd: List[str], env: Dict[str, str], log_name: str) -> subprocess.Popen:
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(C.LOG_DIR / log_name, "w", encoding="utf-8")  # noqa: SIM115 - handle owned by the child process
    return subprocess.Popen(cmd, cwd=str(C.HERE), env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)  # noqa: S603


def start(no_internet: bool = False) -> int:
    kit = C.find_kit_root()
    busy = [p for p in C.FROZEN_PORTS if port_open(p)]
    if busy:
        print(f"[STOP] The frozen demo is running (ports {busy}). Run STOP_DEMO.bat first, then try again.")
        return 2
    for p in (C.API_PORT, C.UI_PORT):
        if port_open(p):
            print(f"[STOP] Port {p} is already in use. Run STOP_LIVE_DEMO.bat first.")
            return 2
    env = runtime_env_checked(kit)
    if no_internet:
        dead = "http://127.0.0.1:9"
        env.update(HTTP_PROXY=dead, HTTPS_PROXY=dead, http_proxy=dead, https_proxy=dead, DDGS_PROXY=dead)
        print("[OFFLINE REHEARSAL] Web access is blocked for this run.")
    pids: Dict[str, int] = {}
    if not port_open(C.OLLAMA_PORT):
        (C.HERE / "ollama_home").mkdir(exist_ok=True)
        proc = spawn([str(find_ollama(kit)), "serve"], env, "ollama.log")
        pids["ollama"] = proc.pid
        if not wait_http(f"http://127.0.0.1:{C.OLLAMA_PORT}/api/version", 60, proc):
            print("[FAIL] Ollama did not start. See live_extension\\logs\\ollama.log")
            save_pids(pids)
            return 1
    py = sys.executable
    api = spawn([py, "-m", "uvicorn", "live_api:app", "--host", "127.0.0.1", "--port", str(C.API_PORT)], env, "live_api.log")
    pids["api"] = api.pid
    save_pids(pids)
    print("Loading the knowledge base and models (first start can take 1-3 minutes)...")
    if not wait_http(f"http://127.0.0.1:{C.API_PORT}/health", 300, api):
        print("[FAIL] Live API did not become ready. See live_extension\\logs\\live_api.log")
        return 1
    ui = spawn([py, "-m", "streamlit", "run", "live_app.py", "--server.address", "127.0.0.1", "--server.port", str(C.UI_PORT),
                "--server.headless", "true", "--browser.gatherUsageStats", "false"], env, "live_ui.log")
    pids["ui"] = ui.pid
    save_pids(pids)
    if not wait_http(f"http://127.0.0.1:{C.UI_PORT}", 90, ui):
        print("[FAIL] Live UI did not start. See live_extension\\logs\\live_ui.log")
        return 1
    print(f"[OK] Live demo ready: http://127.0.0.1:{C.UI_PORT}   (API http://127.0.0.1:{C.API_PORT}/health)")
    return 0


def runtime_env_checked(kit: Path) -> Dict[str, str]:
    env = C.runtime_env(kit)
    env["PYTHONPATH"] = str(C.HERE)
    return env


def save_pids(pids: Dict[str, int]) -> None:
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    old = json.loads(PID_FILE.read_text(encoding="utf-8")) if PID_FILE.exists() else {}
    old.update(pids)
    PID_FILE.write_text(json.dumps(old, indent=2), encoding="utf-8")


def stop() -> int:
    if not PID_FILE.exists():
        print("Nothing to stop (no live services were started by this script).")
        return 0
    pids = json.loads(PID_FILE.read_text(encoding="utf-8"))
    for name in ("ui", "api", "ollama"):
        pid = pids.get(name)
        if not pid:
            continue
        if os.name == "nt":
            r = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True, check=False)  # noqa: S603,S607
            ok = r.returncode == 0
        else:
            try:
                os.kill(pid, 15)
                ok = True
            except OSError:
                ok = False
        print(f"{'[OK]' if ok else '[--]'} {name} (pid {pid}) {'stopped' if ok else 'was not running'}")
    PID_FILE.unlink()
    return 0


def status() -> int:
    for name, port in (("Ollama", C.OLLAMA_PORT), ("Live API", C.API_PORT), ("Live UI", C.UI_PORT),
                       ("Frozen API", C.FROZEN_PORTS[0]), ("Frozen UI", C.FROZEN_PORTS[1])):
        print(f"{name:<11} :{port}  {'UP' if port_open(port) else 'down'}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "start":
        sys.exit(start(no_internet="--no-internet" in sys.argv[2:]))
    sys.exit({"stop": stop, "status": status}.get(cmd, status)())
