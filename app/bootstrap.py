"""Hardware detection, ACE-Step 1.5 status checks, and streaming auto-installer."""
from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from typing import Any, AsyncIterator

APP_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
SIBLING_PY312 = APP_ROOT.parent / "music-studio-mcp" / ".python" / "cpython-3.12-windows-x86_64-none" / "python.exe"
ROCM_721_BASE = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
ROCM_WHEELS = [
    f"{ROCM_721_BASE}rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
    f"{ROCM_721_BASE}rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
    f"{ROCM_721_BASE}rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
    f"{ROCM_721_BASE}rocm-7.2.1.tar.gz",
]
ROCM_TORCH_WHEELS = [
    f"{ROCM_721_BASE}torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    f"{ROCM_721_BASE}torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    f"{ROCM_721_BASE}torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
]


_NVIDIA_MARKERS = ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")
_AMD_IGPU_MARKERS = ("radeon(tm) graphics", "vega ", "610m", "660m", "680m", "740m", "760m", "780m", "880m", "890m")
_AMD_DGPU_MARKERS = ("rx ", "radeon pro", "instinct", "w6", "w7", "w9", "7900", "7800", "7700", "7600", "9070", "9060", "6900", "6800", "6700", "6600")


def classify_gpu_names(names: list[str]) -> dict[str, str]:
    clean = [n.strip() for n in names if n and n.strip()]
    for n in clean:
        low = n.lower()
        if any(m in low for m in _NVIDIA_MARKERS):
            return {"vendor": "nvidia", "name": n}
        if ("amd" in low or "radeon" in low) and "virtual" not in low:
            is_igpu = any(m in low for m in _AMD_IGPU_MARKERS)
            is_dgpu = any(m in low for m in _AMD_DGPU_MARKERS)
            if is_dgpu and not is_igpu:
                return {"vendor": "amd", "name": n}
    if clean:
        return {"vendor": "cpu", "name": clean[0]}
    return {"vendor": "cpu", "name": "CPU Only"}


def recommended_profile(gpu_ok: bool) -> dict[str, Any]:
    if gpu_ok:
        return {
            "device": "cuda",
            "dit_config": "acestep-v15-sft",
            "lm_model": "acestep-5Hz-lm-1.7B",
            "sampler_mode": "heun",
            "inference_steps": 36,
            "guidance_scale": 4.5,
            "shift": 2.0,
            "whisper_model": "turbo",
        }
    return {
        "device": "cpu",
        "dit_config": "acestep-v15-turbo",
        "lm_model": "acestep-5Hz-lm-0.6B",
        "sampler_mode": "euler",
        "inference_steps": 8,
        "guidance_scale": 1.0,
        "shift": 3.0,
        "whisper_model": "small",
    }


def detect_gpu() -> dict[str, str]:
    if os.name != "nt":
        if shutil.which("nvidia-smi"):
            res = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=6)
            if res.returncode == 0 and res.stdout.strip():
                return classify_gpu_names(res.stdout.splitlines())
        if shutil.which("rocminfo"):
            return {"vendor": "amd", "name": "AMD ROCm GPU"}
        return {"vendor": "cpu", "name": "CPU Only"}
    try:
        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
            ],
            capture_output=True,
            text=True,
            timeout=6,
        )
        names = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        return classify_gpu_names(names)
    except Exception:
        pass
    return {"vendor": "cpu", "name": "CPU Only"}


def find_acestep_python(acestep_dir: Path) -> Path | None:
    candidates = [
        acestep_dir / "venv_rocm" / "Scripts" / "python.exe",
        acestep_dir / "venv" / "Scripts" / "python.exe",
        acestep_dir / ".venv" / "Scripts" / "python.exe",
        acestep_dir / "venv_rocm" / "bin" / "python",
        acestep_dir / "venv" / "bin" / "python",
        acestep_dir / ".venv" / "bin" / "python",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _probe_torch(py: Path) -> dict[str, Any]:
    code = (
        "import json, torch; "
        "print(json.dumps({'version': torch.__version__, "
        "'gpu_ok': bool(torch.cuda.is_available()), "
        "'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}))"
    )
    try:
        res = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            import json
            return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {"version": None, "gpu_ok": False, "device": None}


def get_status(engine_cfg: dict) -> dict[str, Any]:
    acestep_dir = Path(engine_cfg.get("acestep_dir") or (APP_ROOT.parent / "ACE-Step-1.5"))
    output_dir = Path(engine_cfg.get("output_dir") or (Path.home() / "Music" / "Antigravity"))
    acestep_present = (acestep_dir / "acestep" / "inference.py").is_file()
    py = find_acestep_python(acestep_dir) if acestep_dir.exists() else None
    torch_info = _probe_torch(py) if py else {"version": None, "gpu_ok": False, "device": None}

    ckpt_dir = acestep_dir / "checkpoints"
    checkpoints = {
        name: (ckpt_dir / name).is_dir()
        for name in ("acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B", "acestep-5Hz-lm-0.6B")
    }
    gpu = detect_gpu()
    ready = bool(
        acestep_present
        and py is not None
        and torch_info.get("version")
        and checkpoints["acestep-v15-turbo"]
    )
    return {
        "app_python": sys.executable,
        "gpu_vendor": gpu["vendor"],
        "gpu_name": gpu["name"],
        "acestep_dir": str(acestep_dir),
        "acestep_present": acestep_present,
        "acestep_python": str(py) if py else None,
        "torch": torch_info,
        "checkpoints": checkpoints,
        "output_dir": str(output_dir),
        "recommended": recommended_profile(bool(torch_info.get("gpu_ok"))),
        "ready": ready,
    }


def _find_py312() -> list[str]:
    if sys.version_info[:2] == (3, 12) and Path(sys.executable).is_file():
        return [sys.executable]
    if SIBLING_PY312.is_file():
        return [str(SIBLING_PY312)]
    if os.name == "nt" and shutil.which("py"):
        return ["py", "-3.12"]
    return [sys.executable]


async def _run_stream(cmd: list[str], cwd: Path) -> AsyncIterator[str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        yield raw.decode("utf-8", "replace").rstrip("\r\n")
    rc = await proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}")


async def stream_install_engine(engine_cfg: dict) -> AsyncIterator[str]:
    acestep_dir = Path(engine_cfg.get("acestep_dir") or (APP_ROOT.parent / "ACE-Step-1.5"))
    req_device = str(engine_cfg.get("device") or "auto").lower()
    gpu = {"vendor": "cpu", "name": "CPU Forced"} if req_device == "cpu" else detect_gpu()
    yield f"[Setup] GPU phat hien: {gpu['name']} ({gpu['vendor']})"

    if not (acestep_dir / "acestep" / "inference.py").is_file():
        yield f"[Setup] Dang tai ACE-Step 1.5 tu GitHub -> {acestep_dir} ..."
        acestep_dir.parent.mkdir(parents=True, exist_ok=True)

        def _download_extract() -> int:
            req = urllib.request.Request(
                "https://github.com/ACE-Step/ACE-Step-1.5/archive/refs/heads/main.zip",
                headers={"User-Agent": "MusicStudioApp/1.0"},
            )
            data = urllib.request.urlopen(req, timeout=90).read()
            zf = zipfile.ZipFile(io.BytesIO(data))
            zf.extractall(acestep_dir.parent)
            extracted = acestep_dir.parent / "ACE-Step-1.5-main"
            if extracted.exists() and not acestep_dir.exists():
                extracted.rename(acestep_dir)
            return len(data)

        nbytes = await asyncio.to_thread(_download_extract)
        yield f"[Setup] Da tai va giai nen ACE-Step 1.5 ({nbytes // 1024} KB)."
    else:
        yield f"[Setup] Da co ma nguon ACE-Step 1.5 tai {acestep_dir}"

    venv_name = "venv_rocm" if gpu["vendor"] == "amd" else "venv"
    py = find_acestep_python(acestep_dir)
    if py is None:
        venv_dir = acestep_dir / venv_name
        base = _find_py312()
        yield f"[Setup] Tao moi truong {venv_name} bang {base}..."
        async for line in _run_stream([*base, "-m", "venv", str(venv_dir)], acestep_dir):
            yield line
        py = venv_dir / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")

    yield "[Setup] Nang cap pip va cai pip-system-certs..."
    async for line in _run_stream([str(py), "-m", "pip", "install", "--upgrade", "pip", "pip-system-certs"], acestep_dir):
        yield line

    torch_info = _probe_torch(py)
    if not torch_info.get("version"):
        if gpu["vendor"] == "amd":
            yield "[Setup] Dang cai AMD ROCm 7.2.1 SDK + PyTorch 2.9.1..."
            async for line in _run_stream([str(py), "-m", "pip", "install", "--no-cache-dir", *ROCM_WHEELS], acestep_dir):
                yield line
            async for line in _run_stream([str(py), "-m", "pip", "install", "--no-cache-dir", *ROCM_TORCH_WHEELS], acestep_dir):
                yield line
        elif gpu["vendor"] == "nvidia":
            yield "[Setup] Dang cai PyTorch CUDA 12.8..."
            async for line in _run_stream(
                [str(py), "-m", "pip", "install", "torch", "torchaudio", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"],
                acestep_dir,
            ):
                yield line
        else:
            yield "[Setup] Dang cai PyTorch CPU..."
            async for line in _run_stream([str(py), "-m", "pip", "install", "torch", "torchaudio", "torchvision"], acestep_dir):
                yield line
    else:
        yield f"[Setup] Da co PyTorch {torch_info['version']} ({torch_info.get('device')})."

    req_file = "requirements-rocm.txt" if (gpu["vendor"] == "amd" and (acestep_dir / "requirements-rocm.txt").is_file()) else "requirements.txt"
    if (acestep_dir / req_file).is_file():
        yield f"[Setup] Dang cai dependencies tu {req_file}..."
        async for line in _run_stream(
            [
                str(py), "-m", "pip", "install", "-r", req_file,
                "python-dotenv", "toml", "imageio-ffmpeg", "diskcache", "python-multipart", "pywavelets", "typer-slim", "hf_xet",
            ],
            acestep_dir,
        ):
            yield line

    yield "[Setup] Dang cai Whisper forced-alignment (tiktoken, more-itertools, openai-whisper, stable-ts)..."
    async for line in _run_stream([str(py), "-m", "pip", "install", "tiktoken", "more-itertools"], acestep_dir):
        yield line
    async for line in _run_stream([str(py), "-m", "pip", "install", "--no-deps", "openai-whisper", "stable-ts"], acestep_dir):
        yield line

    yield "[Setup] Hoan tat cai dat! Checkpoints se duoc tu dong tai o lan tao nhac dau tien."
