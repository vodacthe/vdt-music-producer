"""Unified frozen/portable entrypoint for Music Producer (Web UI, Headless CLI, MCP)."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import threading
import time
import urllib.request
import webbrowser

APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from app import cli_config  # noqa: E402

CLI_SUBCOMMANDS = {
    "status", "config", "library", "compose", "generate", "retune", "karaoke", "serve", "mcp", "retag",
}
VERSION = "1.1.0"


def _open_browser_when_ready(host: str, port: int) -> None:
    url_check = f"http://127.0.0.1:{port}/api/setup/status"
    url_open = f"http://{host}:{port}"
    deadline = time.time() + 20.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url_check, timeout=1.5) as r:
                if r.status == 200:
                    edge = shutil.which("msedge") or shutil.which("chrome")
                    if edge:
                        import subprocess
                        subprocess.Popen([edge, f"--app={url_open}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        webbrowser.open(url_open)
                    return
        except Exception:
            time.sleep(0.3)


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)

    if raw and raw[0] in ("--version", "-V"):
        print(f"vdt-music-producer {VERSION}")
        return 0

    if raw and raw[0] in CLI_SUBCOMMANDS:
        import cli
        return cli.main(raw)

    parser = argparse.ArgumentParser(description="Music Producer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--no-browser", "--headless", dest="headless", action="store_true")
    parser.add_argument("--mcp", action="store_true", help="Run stdio MCP server")
    cli_config.add_config_args(parser)
    args, extra = parser.parse_known_args(raw)

    if args.mcp:
        from app.mcp_server import run_mcp_stdio
        run_mcp_stdio(raw)
        return 0

    cli_config.apply_from_args(args, persist_default=False)

    if not args.headless:
        threading.Thread(target=_open_browser_when_ready, args=(args.host, args.port), daemon=True).start()

    import uvicorn
    from app.main import app as fastapi_app

    uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
