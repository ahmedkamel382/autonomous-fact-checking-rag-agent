"""One-time setup for the v2.6-demo live extension. Safe by design:

  * creates a private environment live_extension\\.venv_live (no admin, nothing global, nothing in the kit)
  * reuses the kit's packages read-only through a .pth link (no second 4 GB torch download)
  * asks pip for a dry run first and REFUSES if pip would change any package the kit already has
  * installs only ddgs + trafilatura and their small helpers (a few MB) into .venv_live

  python live_setup.py install   -> baseline hashes, then the environment
  python live_setup.py record    -> (re)write frozen_baseline_hashes.json
  python live_setup.py verify    -> compare the frozen files with the baseline (run after every demo)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Dict

import live_config as C

VENV = C.HERE / ".venv_live"
REQ = C.HERE / "requirements_live.txt"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chroma_content_hash(p: Path) -> str:
    """Hash every row of the Chroma database except the acquire_write table.

    Chroma adds a row to acquire_write whenever the database is opened (CHECK_DEMO.bat does it too), so the file
    bytes change although no passage, vector id or index entry does. Opened read-only.
    """
    h = hashlib.sha256()
    con = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)
    con.text_factory = bytes
    try:
        tables = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND sql NOT LIKE 'CREATE VIRTUAL%' ORDER BY name").fetchall()
        for (raw,) in tables:
            name = raw.decode()
            if name == "acquire_write":
                continue
            h.update(raw)
            for row in con.execute(f'SELECT * FROM "{name}"'):  # noqa: S608 - names come from the schema
                h.update(repr(row).encode())
    finally:
        con.close()
    return h.hexdigest()


def fingerprint(key: str, p: Path) -> str:
    return chroma_content_hash(p) if key.endswith("(content)") else sha256(p)


def record() -> int:
    kit = C.find_kit_root()
    data = {"pipeline_version": C.FROZEN_VERSION, "files": {k: fingerprint(k, p) for k, p in C.frozen_files(kit).items() if p.is_file()}}
    C.BASELINE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[OK] Recorded {len(data['files'])} frozen file hashes -> {C.BASELINE_FILE.name}")
    return 0


def verify() -> int:
    if not C.BASELINE_FILE.exists():
        print("[FAIL] No baseline yet. Run: python live_setup.py record")
        return 1
    kit = C.find_kit_root()
    base = json.loads(C.BASELINE_FILE.read_text(encoding="utf-8"))["files"]
    now = {k: p for k, p in C.frozen_files(kit).items() if p.is_file()}
    bad = 0
    for k, h in base.items():
        if k not in now:
            print(f"[FAIL] missing  {k}")
            bad += 1
        elif fingerprint(k, now[k]) != h:
            print(f"[FAIL] changed  {k}")
            bad += 1
        else:
            print(f"[OK]   same     {k}")
    print(f"\nFrozen parity: {len(base) - bad}/{len(base)} identical" + ("" if bad else "  -> v2.5.0 untouched"))
    return 1 if bad else 0


def kit_python_and_site(kit: Path) -> tuple[Path, Path]:
    cfg = (kit / ".venv" / "pyvenv.cfg").read_text(encoding="utf-8")
    home = Path(re.search(r"^home\s*=\s*(.+)$", cfg, re.M).group(1).strip())
    base_py = home / ("python.exe" if os.name == "nt" else "python3")
    site = kit / ".venv" / ("Lib/site-packages" if os.name == "nt" else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
    if not base_py.is_file() or not site.is_dir():
        raise FileNotFoundError("Kit Python 3.12 or its .venv packages were not found.")
    return base_py, site


def kit_packages(site: Path) -> Dict[str, str]:
    out = {}
    for d in site.glob("*.dist-info"):
        m = re.match(r"(.+?)-([^-]+)\.dist-info$", d.name)
        if m:
            out[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return out


def install() -> int:
    kit = C.find_kit_root()
    if not C.BASELINE_FILE.exists():
        record()
    base_py, site = kit_python_and_site(kit)
    vpy = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not vpy.exists():
        print("Creating private environment .venv_live ...")
        subprocess.run([str(base_py), "-m", "venv", str(VENV)], check=True)  # noqa: S603
    vsite = VENV / ("Lib/site-packages" if os.name == "nt" else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
    (vsite / "zz_kit_packages.pth").write_text(str(site) + "\n", encoding="utf-8")

    report = C.LOG_DIR / "pip_dry_run.json"
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    print("Checking what pip would install (dry run, nothing is changed) ...")
    subprocess.run([str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "--dry-run", "--quiet",
                    "--report", str(report), "-r", str(REQ)], check=True)  # noqa: S603
    planned = {re.sub(r"[-_.]+", "-", i["metadata"]["name"]).lower(): i["metadata"]["version"]
               for i in json.loads(report.read_text(encoding="utf-8")).get("install", [])}
    kit_pkgs = kit_packages(site)
    clash = {n: (kit_pkgs[n], v) for n, v in planned.items() if n in kit_pkgs}
    if clash:
        print("[STOP] pip would change packages the frozen kit uses. Nothing was installed:")
        for n, (old, new) in clash.items():
            print(f"   {n}: kit {old} -> {new}")
        return 2
    print("Will install into .venv_live only: " + ", ".join(f"{n}=={v}" for n, v in sorted(planned.items())))
    subprocess.run([str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "--quiet", "-r", str(REQ)], check=True)  # noqa: S603
    after = kit_packages(site)
    if after != kit_pkgs:
        print("[FAIL] The kit package list changed. Please tell the team before running anything.")
        return 1
    print("[OK] Setup finished. Kit packages unchanged. Next: START_LIVE_DEMO.bat")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    sys.exit({"install": install, "record": record, "verify": verify}.get(cmd, verify)())
