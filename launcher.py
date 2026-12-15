"""Standalone bootstrapper, headless runner, and desktop launcher for Music Studio App."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

APP_DIR = Path(__file__).resolve().parent
VENV_DIR = APP_DIR / ".venv"
REQ_FILE = APP_DIR / "requirements.txt"
STAMP_FILE = VENV_DIR / ".req.sha256"
SIBLING_PY312 = APP_DIR.parent / "music-studio-mcp" / ".python" / "cpython-3.12-windows-x86_64-none" / "python.exe"


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _find_base_python() -> list[str]:
    if sys.version_info >= (3, 11) and Path(sys.executable).is_file():
        return [sys.executable]
    if SIBLING_PY312.is_file():
        return [str(SIBLING_PY312)]
    if os.name == "nt" and shutil.which("py"):
        return ["py", "-3.12"]
    if shutil.which("python"):
        return ["python"]
    raise RuntimeError("Khong tim thay Python >= 3.11 de khoi tao moi truong.")


def _find_uv() -> str | None:
    sibling_uv = APP_DIR.parent / "uv.exe"
    if sibling_uv.is_file():
        return str(sibling_uv)
    return shutil.which("uv")


def _imports_ok(py: Path) -> bool:
    check = "import fastapi, uvicorn, httpx, pydantic, soundfile, imageio_ffmpeg, mcp"
    res = subprocess.run([str(py), "-c", check], capture_output=True, text=True)
    return res.returncode == 0


def ensure_venv_and_deps(log_stream=sys.stdout) -> Path:
    py = _venv_python()
    if not py.is_file():
        print("[Bootstrap] Dang tao moi truong .venv cho Music Studio App...", file=log_stream, flush=True)
        base = _find_base_python()
        subprocess.run([*base, "-m", "venv", str(VENV_DIR)], check=True, stdout=log_stream, stderr=sys.stderr)

    req_hash = hashlib.sha256(REQ_FILE.read_bytes()).hexdigest()
    cur_hash = STAMP_FILE.read_text(encoding="utf-8").strip() if STAMP_FILE.is_file() else ""
    if cur_hash != req_hash or not _imports_ok(py):
        print("[Bootstrap] Dang tu dong cai dat dependencies (FastAPI, Uvicorn, httpx, audio, MCP)...", file=log_stream, flush=True)
        uv_bin = _find_uv()
        if uv_bin:
            res = subprocess.run([uv_bin, "pip", "install", "--python", str(py), "-r", str(REQ_FILE)], stdout=log_stream, stderr=sys.stderr)
            if res.returncode != 0:
                subprocess.run([str(py), "-m", "pip", "install", "-r", str(REQ_FILE)], check=True, stdout=log_stream, stderr=sys.stderr)
        else:
            subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip"], check=True, stdout=log_stream, stderr=sys.stderr)
            subprocess.run([str(py), "-m", "pip", "install", "-r", str(REQ_FILE)], check=True, stdout=log_stream, stderr=sys.stderr)
        if not _imports_ok(py):
            raise RuntimeError("Cai dat dependencies xong nhung import van that bai.")
        STAMP_FILE.write_text(req_hash, encoding="utf-8")
        print("[Bootstrap] Cai dat xong.", file=log_stream, flush=True)
    return py


def _pick_port(preferred: int) -> int:
    for p in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return preferred


def _wait_ready(url: str, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def _open_app_window(url: str) -> None:
    edge_candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in edge_candidates:
        if exe and Path(exe).is_file():
            subprocess.Popen([exe, f"--app={url}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
    webbrowser.open(url)


def main() -> int:
    parser = argparse.ArgumentParser(description="Music Studio Standalone Launcher")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--no-browser", "--headless", dest="headless", action="store_true")
    parser.add_argument("--mcp", action="store_true", help="Run stdio MCP server")
    parser.add_argument("--cli", action="store_true", help="Forward remaining args to headless cli.py")
    parser.add_argument("--check", action="store_true", help="Only bootstrap venv + deps and verify")
    args, extra = parser.parse_known_args()

    py = ensure_venv_and_deps(log_stream=sys.stderr if (args.mcp or args.cli) else sys.stdout)
    if args.check:
        print(f"BOOTSTRAP_OK {py}")
        return 0

    if args.mcp:
        res = subprocess.run([str(py), str(APP_DIR / "app" / "mcp_server.py"), *extra], cwd=str(APP_DIR))
        return res.returncode

    if args.cli:
        res = subprocess.run([str(py), str(APP_DIR / "cli.py"), *extra], cwd=str(APP_DIR))
        return res.returncode

    child_env = os.environ.copy()
    if extra:
        cfg_res = subprocess.run(
            [str(py), "-m", "app.cli_config", *extra],
            cwd=str(APP_DIR),
            capture_output=True,
            text=True,
        )
        if cfg_res.returncode != 0:
            print(cfg_res.stderr or "CLI config error", file=sys.stderr)
            return cfg_res.returncode
        parsed = json.loads(cfg_res.stdout.strip().splitlines()[-1])
        if parsed.get("config_path"):
            child_env["MUSIC_STUDIO_CONFIG_PATH"] = parsed["config_path"]
        if parsed.get("runtime_overrides"):
            child_env["MUSIC_STUDIO_RUNTIME_OVERRIDES"] = parsed["runtime_overrides"]

    port = _pick_port(args.port)
    url = f"http://{args.host}:{port}"
    print(f"[Music Studio] Starting {'headless ' if args.headless else ''}server at {url} ...")
    proc = subprocess.Popen(
        [str(py), "-m", "uvicorn", "app.main:app", "--host", args.host, "--port", str(port)],
        cwd=str(APP_DIR),
        env=child_env,
    )
    try:
        if _wait_ready(f"http://127.0.0.1:{port}/api/setup/status", timeout=25.0):
            print(f"[Music Studio] Ready at {url}")
            if not args.headless:
                _open_app_window(url)
        else:
            print("[Music Studio] Server cham phan hoi, vui long mo:", url)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait(timeout=5)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
