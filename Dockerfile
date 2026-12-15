FROM python:3.12-slim

LABEL org.opencontainers.image.title="VDT Music Producer" \
      org.opencontainers.image.description="Local AI Music Studio (ACE-Step 1.5, Studio Mastering, Whisper Karaoke MP4, Headless CLI & MCP Server)" \
      org.opencontainers.image.source="https://github.com/vodacthe/vdt-music-producer" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MUSIC_STUDIO_CONFIG_PATH=/data/config.json \
    MUSIC_STUDIO_OUTPUT_DIR=/music \
    MUSIC_STUDIO_ACESTEP_DIR=/engine/ACE-Step-1.5 \
    MUSIC_STUDIO_HOST=0.0.0.0 \
    MUSIC_STUDIO_PORT=7865

RUN apt-get update && apt-get install -y --no-install-recommends \
      libsndfile1 \
      fonts-dejavu-core \
      fonts-noto-core \
      fontconfig \
      ca-certificates \
      git \
      curl \
    && fc-cache -f \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app ./app
COPY cli.py launcher.py vdt_entry.py launch.sh docker-entrypoint.sh README.md README.vi.md AGENTS.md llms.txt LICENSE ./

RUN sed -i 's/\r$//' /app/docker-entrypoint.sh /app/launch.sh \
    && chmod +x /app/docker-entrypoint.sh /app/launch.sh \
    && mkdir -p /data /music /engine

EXPOSE 7865

VOLUME ["/data", "/music", "/engine"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import httpx; r=httpx.get('http://127.0.0.1:7865/api/setup/status', trust_env=False, timeout=4); raise SystemExit(0 if r.status_code==200 else 1)"

ENTRYPOINT ["/app/docker-entrypoint.sh"]
