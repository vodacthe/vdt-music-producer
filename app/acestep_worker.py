"""Worker executed inside ACE-Step 1.5's Python environment to render a song."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import time
import types

for _proxy in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_proxy, None)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: acestep_worker.py <job_spec.json>")

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    acestep_dir = Path(spec["acestep_dir"]).resolve()
    output_dir = Path(spec["output_dir"]).resolve()
    dtype_str = str(spec.get("dtype") or "bfloat16")
    requested_device = str(spec.get("device") or "auto").lower()

    os.environ.setdefault("ACESTEP_LM_BACKEND", "pt")
    if requested_device != "cpu":
        os.environ.setdefault("ACESTEP_ROCM_DTYPE", dtype_str)
    os.environ.setdefault("TORCH_COMPILE_BACKEND", "eager")
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    sys.path.insert(0, str(acestep_dir))

    import imageio_ffmpeg
    import soundfile as sf
    import torch
    import torch.distributed as _dist

    if not _dist.is_available():
        _dist.is_initialized = lambda: False
        sys.modules.setdefault("torch.distributed.nn", types.ModuleType("torch.distributed.nn"))

    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    gpu_avail = bool(torch.cuda.is_available())
    effective_device = "cpu" if (requested_device == "cpu" or not gpu_avail) else "cuda"
    if effective_device == "cpu":
        os.environ.pop("ACESTEP_ROCM_DTYPE", None)
    offload_to_cpu = bool(spec.get("offload_to_cpu", True)) if effective_device != "cpu" else False

    dit_config = str(spec.get("dit_config") or "auto")
    if dit_config == "auto":
        dit_config = "acestep-v15-sft" if effective_device != "cpu" else "acestep-v15-turbo"
    lm_model = str(spec.get("lm_model") or "auto")
    if lm_model == "auto":
        lm_model = "acestep-5Hz-lm-1.7B" if effective_device != "cpu" else "acestep-5Hz-lm-0.6B"

    app_root = str(Path(__file__).resolve().parent.parent)
    if app_root not in sys.path:
        sys.path.append(app_root)
    from app.karaoke import render_karaoke_mp4
    from app.vocal_controls import (
        DEFAULT_ALBUM,
        DEFAULT_ARTIST,
        apply_rubberband_wav,
        apply_studio_mastering,
        build_media_metadata,
        encode_mp3,
        tag_wav_metadata,
    )

    gpu_label = torch.cuda.get_device_name(0) if effective_device != "cpu" else "CPU"
    print(f"[Worker] PyTorch {torch.__version__} | Device: {effective_device} ({gpu_label})", flush=True)
    print(f"[Worker] Loading DiT ({dit_config})...", flush=True)

    dit = AceStepHandler()
    status_msg, ok = dit.initialize_service(
        project_root=str(acestep_dir),
        config_path=dit_config,
        device=effective_device,
        offload_to_cpu=offload_to_cpu,
    )
    if not ok and effective_device != "cpu":
        print(f"[Worker] DiT CUDA/ROCm init failed ({status_msg}), falling back to CPU...", flush=True)
        effective_device = "cpu"
        offload_to_cpu = False
        os.environ.pop("ACESTEP_ROCM_DTYPE", None)
        status_msg, ok = dit.initialize_service(
            project_root=str(acestep_dir),
            config_path=dit_config,
            device="cpu",
            offload_to_cpu=False,
        )
    if not ok:
        raise RuntimeError(f"DiT init failed: {status_msg}")

    llm = LLMHandler()
    lm_used = lm_model
    print(f"[Worker] Loading 5Hz-LM ({lm_used})...", flush=True)
    status_msg, ok = llm.initialize(
        checkpoint_dir=str(acestep_dir / "checkpoints"),
        lm_model_path=lm_used,
        backend="pt",
        device=effective_device,
        offload_to_cpu=offload_to_cpu,
        dtype=None,
    )
    if not ok and lm_used != "acestep-5Hz-lm-0.6B":
        print(f"[Worker] {lm_used} failed ({status_msg}), falling back to acestep-5Hz-lm-0.6B", flush=True)
        lm_used = "acestep-5Hz-lm-0.6B"
        status_msg, ok = llm.initialize(
            checkpoint_dir=str(acestep_dir / "checkpoints"),
            lm_model_path=lm_used,
            backend="pt",
            device=effective_device,
            offload_to_cpu=offload_to_cpu,
            dtype=None,
        )
    if not ok:
        raise RuntimeError(f"LLM init failed: {status_msg}")

    bpm_val = int(spec.get("bpm") or 120)
    dur_val = int(spec.get("duration") or 60)
    seed_val = int(spec.get("seed") if spec.get("seed") is not None else -1)
    is_turbo = "turbo" in dit_config
    raw_steps = int(spec.get("inference_steps") or 0)
    steps_val = raw_steps if raw_steps > 0 else (8 if is_turbo else 36)
    guidance_val = float(spec.get("guidance_scale") if spec.get("guidance_scale") is not None else (1.0 if is_turbo else 4.5))
    shift_val = float(spec.get("shift") if spec.get("shift") is not None else (3.0 if is_turbo else 2.0))
    raw_sampler = str(spec.get("sampler_mode") or "auto").lower()
    sampler_mode = ("euler" if is_turbo else "heun") if raw_sampler == "auto" else raw_sampler
    if sampler_mode not in ("heun", "euler"):
        sampler_mode = "euler" if is_turbo else "heun"
    velocity_ema = float(spec.get("velocity_ema_factor") if spec.get("velocity_ema_factor") is not None else (0.0 if is_turbo else 0.1))
    velocity_norm = float(spec.get("velocity_norm_threshold") if spec.get("velocity_norm_threshold") is not None else (0.0 if is_turbo else 2.0))
    use_adg_val = bool(spec.get("use_adg", not is_turbo))
    use_cot_caption_val = bool(spec.get("use_cot_caption", True))
    master_preset = str(spec.get("master_preset") or "studio_smooth")
    export_video = bool(spec.get("export_video", True))
    pitch_semitones = float(spec.get("pitch_semitones") or 0.0)
    speed_factor = float(spec.get("speed_factor") or 1.0)
    vocal_lang = str(spec.get("vocal_language") or "vi")
    caption = str(spec.get("caption") or "").strip()
    lyrics = str(spec.get("lyrics") or "[Instrumental]").strip()
    title = str(spec.get("title") or "track").strip()
    instrumental = bool(spec.get("instrumental", False))

    params = GenerationParams(
        task_type="text2music",
        thinking=True,
        use_cot_caption=use_cot_caption_val,
        use_cot_metas=False,
        caption=caption,
        lyrics=lyrics,
        instrumental=instrumental,
        bpm=bpm_val,
        timesignature="4",
        vocal_language=vocal_lang,
        duration=dur_val,
        inference_steps=steps_val,
        guidance_scale=guidance_val,
        shift=shift_val,
        use_adg=use_adg_val,
        infer_method="ode",
        sampler_mode=sampler_mode,
        velocity_ema_factor=velocity_ema,
        velocity_norm_threshold=velocity_norm,
        fade_in_duration=0.15,
        fade_out_duration=1.5,
        seed=seed_val,
    )
    gen_cfg = GenerationConfig(
        batch_size=1,
        audio_format="wav",
        use_random_seed=(seed_val < 0),
        seeds=None if seed_val < 0 else [seed_val],
    )

    work_tmp = acestep_dir / "output" / "studio_app_tmp"
    work_tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[Worker] Generating {dur_val}s @ {bpm_val} BPM ({vocal_lang}, {dit_config}, sampler={sampler_mode}, steps={steps_val}, cfg={guidance_val}, shift={shift_val})...", flush=True)
    result = generate_music(dit, llm, params=params, config=gen_cfg, save_dir=str(work_tmp))
    if (not result.success or not result.audios) and params.use_adg:
        print(f"[Worker] Retry with use_adg=False ({result.status_message})...", flush=True)
        params.use_adg = False
        result = generate_music(dit, llm, params=params, config=gen_cfg, save_dir=str(work_tmp))
    if (not result.success or not result.audios) and params.sampler_mode == "heun":
        print(f"[Worker] Retry with sampler_mode=euler ({result.status_message})...", flush=True)
        params.sampler_mode = "euler"
        params.velocity_ema_factor = 0.0
        result = generate_music(dit, llm, params=params, config=gen_cfg, save_dir=str(work_tmp))
    elapsed = round(time.time() - t0, 2)
    if not result.success or not result.audios:
        raise RuntimeError(f"Generation failed: {result.status_message} | {result.error}")

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in title.lower()).strip("-") or "track"
    slug = slug[:40]
    track_dir = Path(mkdtemp(prefix=f"{slug}-{bpm_val}bpm-", dir=output_dir))
    wav_out = track_dir / f"{slug}.wav"
    mp3_out = track_dir / f"{slug}.mp3"
    lyrics_out = track_dir / "lyrics.txt"
    meta_out = track_dir / "meta.json"

    first = result.audios[0]
    src_path = first.get("path")
    if src_path and Path(src_path).is_file():
        shutil.copy2(src_path, wav_out)
    else:
        tensor = first["tensor"].detach().cpu().numpy()
        if tensor.ndim == 2 and tensor.shape[0] <= 2:
            tensor = tensor.T
        sr = int(first.get("sample_rate", 48000))
        sf.write(str(wav_out), tensor, sr, subtype="PCM_16")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if abs(pitch_semitones) > 0.01 or abs(speed_factor - 1.0) > 0.005:
        print(f"[Worker] Applying rubberband pitch={pitch_semitones:+.1f}st speed={speed_factor:.2f}x...", flush=True)
        raw_wav = track_dir / f"{slug}.raw.wav"
        wav_out.replace(raw_wav)
        try:
            apply_rubberband_wav(ffmpeg, raw_wav, wav_out, pitch_semitones=pitch_semitones, speed_factor=speed_factor)
        finally:
            raw_wav.unlink(missing_ok=True)

    media_meta = build_media_metadata(
        title=title,
        artist=DEFAULT_ARTIST,
        album=DEFAULT_ALBUM,
        caption=caption,
        bpm=bpm_val,
        vocal_language=vocal_lang,
        lyrics="" if instrumental else lyrics,
        comment=f"{DEFAULT_ARTIST} | {bpm_val} BPM | {dit_config} | {master_preset}",
    )

    if master_preset != "off":
        print(f"[Worker] Applying studio mastering ({master_preset})...", flush=True)
        pre_master_wav = track_dir / f"{slug}.premaster.wav"
        wav_out.replace(pre_master_wav)
        try:
            apply_studio_mastering(ffmpeg, pre_master_wav, wav_out, preset=master_preset, metadata=media_meta)
        finally:
            pre_master_wav.unlink(missing_ok=True)
    else:
        tag_wav_metadata(ffmpeg, wav_out, media_meta)

    encode_mp3(ffmpeg, wav_out, mp3_out, metadata=media_meta)
    lyrics_out.write_text(lyrics + "\n", encoding="utf-8")

    # Free ACE-Step models from VRAM before Whisper forced alignment.
    del dit, llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mp4_name: str | None = None
    align_info: dict[str, object] = {}
    if export_video:
        mp4_out = track_dir / f"{slug}-karaoke.mp4"
        print(f"[Worker] Aligning vocals & rendering karaoke MP4 ({mp4_out.name})...", flush=True)
        try:
            render_karaoke_mp4(
                ffmpeg,
                wav_out,
                mp4_out,
                lyrics="" if instrumental else lyrics,
                title=title,
                subtitle=f"{bpm_val} BPM · {dit_config} · {master_preset}",
                vocal_language=vocal_lang,
                acestep_dir=acestep_dir,
                use_whisper_align=True,
                align_info=align_info,
                device=effective_device,
                model_name="auto",
                metadata=media_meta,
            )
            print(f"[Worker] Karaoke alignment: {align_info.get('engine')}", flush=True)
            mp4_name = mp4_out.name
        except Exception as exc:
            print(f"[Worker] Karaoke MP4 warning: {exc}", flush=True)

    meta = {
        "title": title,
        "artist": DEFAULT_ARTIST,
        "album": DEFAULT_ALBUM,
        "album_artist": DEFAULT_ARTIST,
        "genre": media_meta["genre"],
        "year": media_meta["date"],
        "caption": caption,
        "bpm": bpm_val,
        "duration": dur_val,
        "vocal_language": vocal_lang,
        "seed": seed_val,
        "lm_model": lm_used,
        "dit_config": dit_config,
        "effective_device": effective_device,
        "inference_steps": steps_val,
        "guidance_scale": guidance_val,
        "shift": shift_val,
        "sampler_mode": params.sampler_mode,
        "velocity_ema_factor": params.velocity_ema_factor,
        "use_cot_caption": use_cot_caption_val,
        "master_preset": master_preset,
        "vocal_gender": spec.get("vocal_gender", "male"),
        "vocal_tone": spec.get("vocal_tone", "warm_mid"),
        "rap_speed": spec.get("rap_speed", "medium"),
        "vocal_clarity": spec.get("vocal_clarity", "studio_clear"),
        "vocal_custom": spec.get("vocal_custom", ""),
        "pitch_semitones": pitch_semitones,
        "speed_factor": speed_factor,
        "mp4": mp4_name,
        "karaoke_alignment": align_info.get("engine"),
        "elapsed_sec": elapsed,
    }
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "folder": track_dir.name,
        "dir": str(track_dir.resolve()),
        "wav": wav_out.name,
        "mp3": mp3_out.name,
        "mp4": mp4_name,
        "lyrics": lyrics_out.name,
        "meta": meta,
    }
    print("RESULT_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
