<p align="center">
  <img src="app/static/logo.png" alt="Music Producer Logo" width="110" />
</p>

<h1 align="center">Music Producer</h1>

<p align="center">
  <strong>Phòng thu nhạc AI nội bộ · Diffusion Heun &amp; Studio Mastering · Video Karaoke Whisper MP4 · Headless CLI · MCP Server cho AI Agent</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | <b>Tiếng Việt</b> | <a href="AGENTS.md">Hướng dẫn cho AI Agent (Claude, Codex, Copilot, Antigravity)</a>
</p>

---

**Music Producer** (`vdt-music-producer`) là ứng dụng tạo nhạc AI chạy hoàn toàn trên máy cá nhân với lõi **ACE-Step 1.5**, chuỗi xử lý âm thanh **FFmpeg Studio Mastering**, tự động xuất **Video Karaoke Sing-Along MP4** khớp lời từng từ bằng **Whisper DTW Forced Alignment**, trợ lý viết lời **BYOM** (OpenCode Go, XingChiAPI, LM Studio, Ollama...), chạy **Headless CLI**, và tích hợp sẵn **MCP Server**.

Đặc biệt: ngay cả khi **Studio không cấu hình API key AI nào** (`--openCodeKey ""`), các AI Agent ngoài như **Antigravity, Claude Code, Codex CLI, GitHub Copilot, Cursor** vẫn tự viết `title`/`caption`/`lyrics` rồi gọi thẳng tool `studio_generate_song` để tạo ra bài hát hoàn chỉnh kèm video karaoke.

---

## Tính năng nổi bật

- **Tự động nhận diện GPU / CPU (`auto` / `cuda` / `cpu`)**
  - Tự phân biệt GPU rời (**NVIDIA CUDA**, **AMD ROCm**) với card tích hợp (AMD iGPU / Intel UHD) để không cài nhầm driver khi chạy trên máy không có GPU rời.
  - Có GPU: dùng `acestep-v15-sft` (`Heun` 2nd-order 36 steps, CFG 4.5, Shift 2.0) + `5Hz-LM 1.7B` + Whisper `turbo`; tự fallback về CPU nếu khởi tạo GPU lỗi.
  - Chỉ có CPU: tự chuyển sang `acestep-v15-turbo` (`Euler` 8 steps) + `5Hz-LM 0.6B` + Whisper `small`.
- **Studio Mastering & Chỉnh giọng tức thì (1 giây)**
  - Preset Mastering (`studio_smooth`, `warm_analog`, `club_punch`, `off`) lọc ù 290 Hz, giảm chói gắt 4.5 kHz, tăng độ ấm/thoáng, nén glue và chuẩn hóa `-14 LUFS` ở chuẩn `48 kHz` stereo rồi xuất `MP3 256k`.
  - Hỗ trợ đổi cao độ (`±6` nửa cung) và tốc độ (`0.75x..1.35x`) bằng Rubberband giữ nguyên formant giọng.
- **Tự xuất Video Karaoke Sing-Along MP4**
  - Dùng **Whisper (`stable-ts`)** lọc dải vocal `120–6000 Hz` để căn khớp từng chữ vào âm thanh thật, hiển thị chữ chạy vàng (`\kf`), nhắc *"Chuẩn bị..."* trước câu vào nhịp và sóng nhạc live `1280×720 30fps`.
- **Bring Your Own Model (BYOM) tùy biến sâu**
  - Đủ 4 chuẩn API: `openai_chat`, `openai_responses`, `anthropic_messages`, `gemini_generate`.
  - Chỉnh được `stream = true / false`, `User-Agent` (mặc định sẵn `opencode/2.0.22`), `Endpoint Override`, `Extra Headers`, và test thử cấu hình trực tiếp trước khi lưu.
- **Chạy Headless & Cấu hình qua CLI Parameter**
  - Truyền tham số trực tiếp như `--openCodeKey ""`, `--xingChiKey "..."`, `--apiStyle`, `--stream false`, `--userAgent`, `--device cpu`, `--outputDir`... (chỉ áp dụng cho phiên chạy hoặc lưu cứng với `--save-config`).

---

## Hướng dẫn cài đặt & khởi chạy nhanh

### Cách 1 — Tải bản Build sẵn (GitHub Releases)

1. Vào [Releases](https://github.com/vodacthe/vdt-music-producer/releases) tải bản đúng hệ điều hành:
   - Windows: `vdt-music-producer-vX.Y.Z-windows-x64.zip`
   - Linux: `vdt-music-producer-vX.Y.Z-linux-x64.tar.gz`
   - macOS: `vdt-music-producer-vX.Y.Z-macos-arm64.tar.gz`
2. Giải nén và chạy:
   - Mở giao diện Web: `vdt-music-producer.exe` (Windows) hoặc `./vdt-music-producer`
   - Chạy headless không mở trình duyệt: `vdt-music-producer --headless --openCodeKey ""`
   - Chạy làm MCP Server: `vdt-music-producer --mcp`

### Cách 2 — Chạy từ mã nguồn (Tự động cài môi trường Python)

Yêu cầu Python 3.11+ (khuyên dùng Python 3.12):

```bash
git clone https://github.com/vodacthe/vdt-music-producer.git
cd vdt-music-producer
```

- **Windows:** chạy `.\launch.bat` (mở app) hoặc `.\launch.bat --headless` (chạy nền headless)
- **Linux / macOS:** chạy `chmod +x launch.sh && ./launch.sh`

Ở lần tạo nhạc đầu tiên, vào tab **Hệ thống & Cài đặt** bấm **Auto-Install Dependency (ACE-Step 1.5)** để tool tự nhận GPU/CPU, cài PyTorch (ROCm / CUDA / CPU) và Whisper.

### Cách 3 — Chạy bằng Docker (`ghcr.io/vodacthe/vdt-music-producer:latest`)

```bash
# 1. Chạy Web UI bằng Docker Compose (tự lưu config, nhạc & ACE-Step ra thư mục docker-data/)
docker compose up -d
# Hoặc chạy trực tiếp từ image GHCR:
docker run -d --name vdt-music-producer -p 7865:7865 \
  -v $(pwd)/docker-data/config:/data \
  -v $(pwd)/docker-data/music:/music \
  -v $(pwd)/docker-data/engine:/engine \
  ghcr.io/vodacthe/vdt-music-producer:latest --openCodeKey ""

# 2. Chạy lệnh Headless CLI trong Docker
docker run --rm -v $(pwd)/docker-data/music:/music \
  ghcr.io/vodacthe/vdt-music-producer:latest status --openCodeKey "" --device cpu

# 3. Dùng Docker làm stdio MCP Server cho AI Agent
docker run -i --rm \
  -v $(pwd)/docker-data/config:/data \
  -v $(pwd)/docker-data/music:/music \
  -v $(pwd)/docker-data/engine:/engine \
  ghcr.io/vodacthe/vdt-music-producer:latest --mcp --openCodeKey ""
```

---

## Cấu hình MCP cho các AI Agent (Claude, Codex, Copilot, Antigravity)

> Xem thêm tài liệu rút gọn dành riêng cho Agent tại **[AGENTS.md](AGENTS.md)** và **[llms.txt](llms.txt)**.

### Antigravity (`~/.gemini/config/mcp_config.json`) hoặc Claude Desktop
```json
{
  "mcpServers": {
    "music-producer": {
      "command": "<DUONG_DAN_REPO>/.venv/Scripts/python.exe",
      "args": [
        "<DUONG_DAN_REPO>/app/mcp_server.py",
        "--openCodeKey",
        ""
      ]
    }
  }
}
```
*(Trên Linux/macOS đổi `.venv/Scripts/python.exe` thành `.venv/bin/python`.)*

### Claude Code
```bash
claude mcp add music-producer -- /path/to/vdt-music-producer/.venv/bin/python /path/to/vdt-music-producer/app/mcp_server.py --openCodeKey ""
```

### OpenAI Codex CLI (`~/.codex/config.toml`)
```toml
[mcp_servers.music_producer]
command = "/path/to/vdt-music-producer/.venv/bin/python"
args = ["/path/to/vdt-music-producer/app/mcp_server.py", "--openCodeKey", ""]
```

### GitHub Copilot / VS Code (`.vscode/mcp.json`)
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

### Quy trình khi Studio không có AI Key
1. Agent gọi `studio_status` kiểm tra máy sẵn sàng.
2. Agent tự sáng tác `title`, `caption` (thể loại, BPM, nhạc cụ, chất giọng) và `lyrics` (`[intro]`, `[verse]`, `[chorus]`, `[outro]`).
3. Agent gọi thẳng `studio_generate_song(...)` → trả về đường dẫn `.wav`, `.mp3` đã master và `-karaoke.mp4` đã khớp chữ.

---

## Ví dụ lệnh Headless CLI

```powershell
# Kiểm tra phần cứng & trạng thái không dùng BYOM key
.\.venv\Scripts\python.exe cli.py status --openCodeKey "" --device auto

# Tạo nhạc hoàn chỉnh + Master + Video Karaoke MP4 hoàn toàn headless
.\.venv\Scripts\python.exe cli.py generate ^
  --title "rap-demo" ^
  --caption "Vietnamese boom bap rap, 94 BPM, warm Rhodes, punchy kick" ^
  --lyrics "[intro]\n\n[verse]\nTest tao nhac bang dong lenh\n\n[chorus]\nMusic Producer chay muot" ^
  --bpm 94 --duration 60 --master studio_smooth --openCodeKey ""

# Master lại bài cũ trong 1 giây
.\.venv\Scripts\python.exe cli.py retune --folder rap-demo-94bpm-xxxx --file rap-demo.wav --master warm_analog

# Chạy web server headless với tham số CLI
.\launch.bat --headless --port 7865 --openCodeKey "" --device cpu
```
