<p align="center">
  <img src="app/static/logo.png" alt="Music Producer Logo" width="110" />
</p>

<h1 align="center">Music Producer</h1>

<p align="center">
  <strong>Local AI Music Studio · Heun Diffusion &amp; Studio Mastering · Whisper Karaoke MP4 · Headless CLI · Native MCP Server</strong>
</p>

<p align="center">
  <a href="https://github.com/vodacthe/vdt-music-producer/actions/workflows/ci.yml"><img src="https://github.com/vodacthe/vdt-music-producer/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/vodacthe/vdt-music-producer/releases"><img src="https://img.shields.io/github/v/release/vodacthe/vdt-music-producer?include_prereleases&label=Release" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
  <br />
  <b>English</b> | <a href="README.vi.md">Tiếng Việt</a> | <a href="AGENTS.md">AI Agent Setup Guide (Claude, Codex, Copilot, Antigravity)</a>
</p>

---

**Music Producer** (`vdt-music-producer`) is a standalone local music generation workstation powered by **ACE-Step 1.5**, a studio FFmpeg mastering DSP chain, **Whisper forced-alignment karaoke MP4 rendering**, **Bring Your Own Model (BYOM)** lyrics/style copilot, a **100% headless CLI**, and a **native stdio MCP Server**.

External AI agents (**Antigravity, Claude Code, Claude Desktop, OpenAI Codex, GitHub Copilot, Cursor**) can install and operate it **with zero BYOM API keys configured on Studio** — the calling agent composes the title, style caption, and lyrics directly and calls `studio_generate_song` over MCP or `cli.py generate`.

---

## Key Features

- **GPU & CPU Auto-Detection (`auto` / `cuda` / `cpu`)**
  - Automatically detects discrete **NVIDIA CUDA** or **AMD ROCm (`gfx1201`/RDNA)** GPUs vs integrated graphics (AMD iGPU / Intel UHD) and CPU-only hosts.
  - GPU profile defaults to **SFT 2B (`Heun` 2nd-order sampler, 36 steps, CFG 4.5, Shift 2.0) + 5Hz-LM 1.7B + Whisper `turbo`**, with automatic fallback to CPU if GPU init fails.
  - CPU-only profile switches automatically to **Turbo 2B (`Euler`, 8 steps) + 5Hz-LM 0.6B + Whisper `small`**.
- **Studio Mastering DSP Chain**
  - Presets (`studio_smooth`, `warm_analog`, `club_punch`, `off`) apply rumble highpass, mud cut (~290 Hz), de-harsh (~4.5 kHz), air lift, glue compression, stereo widening, and `-14 LUFS` loudness normalization at `48 kHz` stereo before `256k MP3` encoding.
  - Instant 1-second **Master / Pitch / Speed Retune** on existing tracks (Rubberband formant-preserved pitch & tempo, automatically bypassed when only mastering).
- **Vocal-Synced Karaoke Sing-Along MP4**
  - Uses **Whisper cross-attention DTW forced alignment (`stable-ts`)** filtered to vocal frequencies (`120–6000 Hz`) for word-by-word gold wipe (`\kf`) ASS subtitles + `1280x720` waveform visualizer (`H.264 + AAC`).
- **Bring Your Own Model (BYOM) Copilot**
  - Supports **OpenAI Chat Completions (`/chat/completions`)**, **OpenAI Responses API (`/responses`)**, **Anthropic Messages (`/messages`)**, and **Google Gemini (`:generateContent`)**, with per-profile **`stream = true / false`** and custom **`User-Agent`** (built-in presets for **OpenCode Go**, **XingChiAPI**, **LM Studio**, **Ollama**).
- **Headless CLI + Native Stdio MCP Server**
  - Override any API key, URL, device, or output directory via CLI flags (`--openCodeKey ""`, `--xingChiKey ...`, `--device cpu`, `--outputDir ...`, `--save-config`) — ephemeral in memory by default or persisted with `--save-config`.

---

## Quick Start

### Option A — Pre-built Release Binaries (Windows / Linux / macOS)

1. Download the archive for your OS from [GitHub Releases](https://github.com/vodacthe/vdt-music-producer/releases):
   - `vdt-music-producer-vX.Y.Z-windows-x64.zip`
   - `vdt-music-producer-vX.Y.Z-linux-x64.tar.gz`
   - `vdt-music-producer-vX.Y.Z-macos-arm64.tar.gz`
2. Extract and run:
   - **Desktop Web UI:** `./vdt-music-producer` (or double-click `vdt-music-producer.exe` on Windows)
   - **Headless Server:** `./vdt-music-producer --headless --port 7865 --openCodeKey ""`
   - **CLI Status:** `./vdt-music-producer status`
   - **MCP Stdio Server:** `./vdt-music-producer --mcp`

### Option B — From Source (Auto-Bootstrap Python Environment)

Requires Python 3.11+ (3.12 recommended):

```bash
git clone https://github.com/vodacthe/vdt-music-producer.git
cd vdt-music-producer
```

- **Windows:** `.\launch.bat` (Web UI) or `.\launch.bat --headless` (headless server)
- **Linux / macOS:** `chmod +x launch.sh && ./launch.sh` (or `./launch.sh --headless`)

On the first AI generation, open **System & Settings** in the Web UI (or call `POST /api/setup/install`) to auto-install ACE-Step 1.5 (`ROCm 7.2.1` for discrete AMD, `CUDA 12.8` for NVIDIA, or `PyTorch CPU` + Whisper alignment).

### Option C — Docker (`ghcr.io/vodacthe/vdt-music-producer:latest`)

```bash
# 1. Pull pre-built image from GitHub Container Registry & run with Compose
docker compose up -d
# Or run directly:
docker run -d --name vdt-music-producer -p 7865:7865 \
  -v $(pwd)/docker-data/config:/data \
  -v $(pwd)/docker-data/music:/music \
  -v $(pwd)/docker-data/engine:/engine \
  ghcr.io/vodacthe/vdt-music-producer:latest --openCodeKey ""

# 2. Headless CLI inside Docker
docker run --rm -v $(pwd)/docker-data/music:/music \
  ghcr.io/vodacthe/vdt-music-producer:latest status --openCodeKey "" --device cpu

# 3. Containerized stdio MCP Server (for Claude/Codex/Copilot/Antigravity)
docker run -i --rm \
  -v $(pwd)/docker-data/config:/data \
  -v $(pwd)/docker-data/music:/music \
  -v $(pwd)/docker-data/engine:/engine \
  ghcr.io/vodacthe/vdt-music-producer:latest --mcp --openCodeKey ""
```

---

## AI Agent & MCP Integration (Zero Studio Key Required)

Even if Music Producer has **no BYOM API key configured** (e.g. launched with `--openCodeKey "" --xingChiKey ""`), any MCP-compatible AI agent can compose lyrics/captions itself and invoke **`studio_generate_song`** directly.

For full copy-paste recipes tailored to AI coding agents, see **[AGENTS.md](AGENTS.md)** and **[llms.txt](llms.txt)**.

### MCP Server Registration

Use `.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` (Linux/macOS) with `app/mcp_server.py` (or the compiled `vdt-music-producer` binary with `--mcp`):

#### Claude Code
```bash
claude mcp add music-producer -- /path/to/vdt-music-producer/.venv/bin/python /path/to/vdt-music-producer/app/mcp_server.py --openCodeKey ""
```

#### OpenAI Codex CLI (`~/.codex/config.toml`)
```toml
[mcp_servers.music_producer]
command = "/path/to/vdt-music-producer/.venv/bin/python"
args = ["/path/to/vdt-music-producer/app/mcp_server.py", "--openCodeKey", ""]
```

#### VS Code / GitHub Copilot (`.vscode/mcp.json`) & Cursor (`.cursor/mcp.json`)
```json
{
  "servers": {
    "music-producer": {
      "type": "stdio",
      "command": "python",
      "args": [
        "${workspaceFolder}/app/mcp_server.py",
        "--openCodeKey",
        ""
      ]
    }
  }
}
```
*(In Cursor / Claude Desktop / Antigravity `mcp_config.json`, place the entry under `"mcpServers"` without `"type": "stdio"`.)*

### Available MCP Tools (`7`)

| Tool | Purpose | Works Without BYOM Key? |
|---|---|---|
| `studio_status` | Hardware/GPU/CPU detection, ACE-Step readiness, BYOM status | Yes |
| `studio_configure` | Configure BYOM keys, endpoints, `device`, `output_dir`, `dit_config` | Yes |
| `studio_generate_song` | Render WAV + 256k MP3 + Mastered audio + Whisper Karaoke MP4 | **Yes (Direct Agent Mode)** |
| `studio_compose_lyrics` | Draft lyrics via Studio BYOM LLM (returns direct-agent hint if no key) | Graceful hint |
| `studio_retune_master` | 1-second Studio Mastering & Rubberband pitch/speed adjustment | Yes |
| `studio_export_karaoke` | Render Whisper-aligned Karaoke MP4 from existing WAV/MP3 | Yes |
| `studio_list_tracks` | List exported tracks and file URLs/paths in `output_dir` | Yes |

---

## Headless CLI Reference

Every command outputs machine-readable JSON on `stdout` (progress logs go to `stderr`):

```bash
# 1. Inspect hardware & status without BYOM keys
python cli.py status --openCodeKey "" --device auto

# 2. Generate a song headlessly (GPU auto-detected, falls back cleanly on CPU)
python cli.py generate \
  --title "demo-track" \
  --caption "Vietnamese boom-bap rap, 94 BPM, warm Rhodes, punchy kick" \
  --lyrics "[intro]\n\n[verse]\nLen nhac bang AI ngay tren may tinh\n\n[chorus]\nMusic Producer chay muot nhu studio" \
  --bpm 94 --duration 60 --master studio_smooth --openCodeKey ""

# 3. Apply studio mastering / pitch / speed to an existing track
python cli.py retune --folder demo-track-94bpm-xxxx --file demo-track.wav --master warm_analog --pitch -1.5

# 4. Re-export Karaoke MP4 with Whisper alignment
python cli.py karaoke --folder demo-track-94bpm-xxxx --file demo-track.wav

# 5. Start headless web UI with runtime-only or persisted CLI overrides
python launcher.py --headless --port 7865 --openCodeKey "" --device cpu
python launcher.py --headless --xingChiKey "sk-..." --model "gpt-6.3-astra" --apiStyle openai_responses --save-config
```

### Supported CLI Configuration Flags

`--openCodeKey`, `--xingChiKey`, `--apiKey`, `--baseUrl`, `--endpointPath`, `--model`, `--apiStyle` (`openai_chat` \| `openai_responses` \| `anthropic_messages` \| `gemini_generate`), `--stream` (`true` \| `false`), `--userAgent`, `--extraHeaders`, `--activeProvider`, `--outputDir`, `--acestepDir`, `--ditConfig`, `--lmModel`, `--dtype` (`bfloat16` \| `float16` \| `float32`), `--device` (`auto` \| `cpu` \| `cuda`), `--offloadToCpu`, `--configPath`, `--saveConfig`.

---

## Testing

```bash
python -m unittest -v tests.test_byom tests.test_api tests.test_cli_mcp
```

## License

MIT — see [LICENSE](LICENSE).
