# AGENTS.md — Machine Guide for AI Coding & Tool Agents

> Target repo: **Music Producer** (`vodacthe/vdt-music-producer`)
> Intended readers: **Claude Code, OpenAI Codex, GitHub Copilot, Cursor, Antigravity, OpenCode**.

## 1. Purpose & Core Design Rule

`music-studio-app` (`Music Producer`) generates local music (`WAV` + `256k MP3`), applies FFmpeg Studio Mastering, and renders Whisper-aligned sing-along karaoke videos (`MP4`).

**Critical Agent Rule:**
You do **NOT** need a BYOM LLM API key configured inside Music Producer to generate music.
If `byom_configured` is `false` (for example `--openCodeKey "" --xingChiKey ""`), **you (the calling AI Agent)** should write the `title`, `caption` (genre, BPM, instruments, mood, vocal style), and structured `lyrics` (`[intro]`, `[verse]`, `[chorus]`, `[outro]`), and call `studio_generate_song` (via MCP) or `cli.py generate` (via shell) directly.

---

## 2. Fast Setup for AI Agents

### Windows (PowerShell)
```powershell
git clone https://github.com/vodacthe/vdt-music-producer.git
cd vdt-music-producer
.\launch.bat --check
# Optional: verify tests
.\.venv\Scripts\python.exe -m unittest -v tests.test_byom tests.test_api tests.test_cli_mcp
```

### Linux / macOS
```bash
git clone https://github.com/vodacthe/vdt-music-producer.git
cd vdt-music-producer
chmod +x launch.sh
./launch.sh --check
./.venv/bin/python -m unittest -v tests.test_byom tests.test_api tests.test_cli_mcp
```

*Important:* All CLI commands print JSON to `stdout` and logs to `stderr`. Pass `--openCodeKey ""` if testing or running without external LLM keys.

---

## 3. MCP Registration Templates

### Generic Stdio MCP (Claude Desktop / Antigravity / Cursor)
```json
{
  "mcpServers": {
    "music-producer": {
      "command": "<ABS_REPO_PATH>/.venv/bin/python",
      "args": ["<ABS_REPO_PATH>/app/mcp_server.py", "--openCodeKey", ""]
    }
  }
}
```
Windows Python path: `<ABS_REPO_PATH>\.venv\Scripts\python.exe`.
If using a compiled Release binary instead of Python source:
```json
{
  "mcpServers": {
    "music-producer": {
      "command": "<ABS_DIR>/vdt-music-producer",
      "args": ["--mcp", "--openCodeKey", ""]
    }
  }
}
```

If using the Docker image (`ghcr.io/vodacthe/vdt-music-producer:latest`) as MCP server:
```json
{
  "mcpServers": {
    "music-producer": {
      "command": "docker",
      "args": [
        "run", "-i", "--rm",
        "-v", "<ABS_DATA_DIR>:/data",
        "-v", "<ABS_MUSIC_DIR>:/music",
        "-v", "<ABS_ENGINE_DIR>:/engine",
        "ghcr.io/vodacthe/vdt-music-producer:latest",
        "--mcp", "--openCodeKey", ""
      ]
    }
  }
}
```

### Claude Code
```bash
claude mcp add music-producer -- <ABS_REPO_PATH>/.venv/bin/python <ABS_REPO_PATH>/app/mcp_server.py --openCodeKey ""
```

### OpenAI Codex CLI (`~/.codex/config.toml`)
```toml
[mcp_servers.music_producer]
command = "<ABS_REPO_PATH>/.venv/bin/python"
args = ["<ABS_REPO_PATH>/app/mcp_server.py", "--openCodeKey", ""]
```

### VS Code / GitHub Copilot (`.vscode/mcp.json`)
```json
{
  "servers": {
    "music-producer": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/Scripts/python.exe",
      "args": ["${workspaceFolder}/app/mcp_server.py", "--openCodeKey", ""]
    }
  }
}
```

---

## 4. Recommended MCP Tool Workflow

1. Call `studio_status()`.
   - Check `agent_direct_mode_ready`.
   - If `false`, ask the user to click **Auto-Install** in Web UI System tab or call `POST /api/setup/install` on the HTTP server (ACE-Step 1.5 + PyTorch ROCm/CUDA/CPU + Whisper).
2. Decide `lyrics` & `caption`:
   - If `byom_configured == true` and you want Studio's configured LLM to draft lyrics, call `studio_compose_lyrics(brief, vocal_language)`.
   - Otherwise (recommended when you are Claude/Codex/Copilot/Antigravity): compose `title`, `caption`, and `lyrics` yourself.
3. Call `studio_generate_song(...)`:
   - `device="auto"`, `dit_config="auto"`, `lm_model="auto"`, `sampler_mode="auto"`, `inference_steps=0` automatically select the best GPU (`sft` + `heun`) or CPU (`turbo` + `euler`) settings.
   - `master_preset="studio_smooth"` (or `"warm_analog"`, `"club_punch"`, `"off"`).
   - `export_video=true` renders `<slug>-karaoke.mp4` aligned via Whisper DTW.
4. Post-processing shortcuts (fast, ~1s CPU):
   - `studio_retune_master(folder, filename, pitch_semitones=0.0, speed_factor=1.0, master_preset="warm_analog")`
   - `studio_export_karaoke(folder, filename, lyrics=None, use_whisper_align=True)`

---

## 5. Headless CLI Commands (When MCP Is Unavailable)

```bash
python cli.py status --openCodeKey ""
python cli.py library --limit 10
python cli.py generate --title "song" --caption "..." --lyrics-file lyrics.txt --bpm 94 --duration 60 --openCodeKey ""
python cli.py retune --folder <folder> --file <wav_or_mp3> --master studio_smooth
python cli.py karaoke --folder <folder> --file <wav_or_mp3>
python cli.py serve --headless --port 7865 --openCodeKey ""
```

---

## 6. Codebase Architecture & Guardrails

- `app/bootstrap.py`: hardware classification (`classify_gpu_names` separates discrete CUDA/ROCm from integrated GPUs) + streaming dependency installer.
- `app/config_store.py` & `app/cli_config.py`: atomic config store (`data/config.json`, gitignored!) + ephemeral/persisted CLI overrides.
- `app/acestep_worker.py`: ACE-Step 1.5 runner inside `ACE-Step-1.5` venv (`venv_rocm` or `venv`).
- `app/vocal_controls.py`: vocal tags + FFmpeg Rubberband + Studio Mastering presets.
- `app/align_worker.py` & `app/karaoke.py`: Whisper `stable-ts` forced alignment + ASS `\kf` + `showwaves` MP4 export.
- `app/mcp_server.py`: stdio MCP server (strictly zero `stdout` outside MCP JSON-RPC frames — write logs to `sys.stderr`).
- `vdt_entry.py`: frozen release entrypoint.
- Security: NEVER commit or log `data/config.json` or raw API keys. Keep all `/api/audio/` file access contained inside `output_dir`.
