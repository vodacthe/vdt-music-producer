const state = {
  providers: [],
  activeProviderId: null,
  selectedProviderId: null,
  engine: {},
  status: {},
  playing: { folder: null, filename: null, title: "", files: [] },
  viewerText: "",
};

const $ = (id) => document.getElementById(id);

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

async function consumeSse(url, body, onEvent) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const frame = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      let ev = "message";
      const dataLines = [];
      for (const line of frame.split(/\r?\n/)) {
        if (line.startsWith("event:")) ev = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (dataLines.length) {
        try {
          onEvent(ev, JSON.parse(dataLines.join("\n")));
        } catch {
          /* ignore malformed frame */
        }
      }
    }
  }
}

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });
}

function renderProviders() {
  const sel = $("studio-provider-select");
  sel.innerHTML = "";
  state.providers.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.name} [${p.api_style} | stream=${p.stream}]`;
    if (p.id === state.activeProviderId) opt.selected = true;
    sel.appendChild(opt);
  });

  const active = state.providers.find((p) => p.id === state.activeProviderId);
  const pillByom = $("pill-byom");
  if (active) {
    pillByom.textContent = `BYOM: ${active.name} (${active.api_style}, stream=${active.stream})`;
    pillByom.className = "pill " + (active.has_api_key ? "ok" : "warn");
  }

  const list = $("provider-list");
  list.innerHTML = "";
  state.providers.forEach((p) => {
    const el = document.createElement("div");
    el.className = "provider-item" + (p.id === state.selectedProviderId ? " selected" : "");
    el.innerHTML = `
      <div class="provider-top">
        <strong>${escapeHtml(p.name)}</strong>
        ${p.id === state.activeProviderId ? '<span class="badge">Active</span>' : ""}
      </div>
      <div class="muted" style="font-size:11.5px; margin-top:4px;">
        ${escapeHtml(p.api_style)} · stream=${p.stream} · key=${p.has_api_key ? escapeHtml(p.api_key_preview) : "chưa nhập"}
      </div>
      <div class="muted" style="font-size:11px; overflow:hidden; text-overflow:ellipsis;">UA: ${escapeHtml(p.user_agent || "(default)")}</div>
    `;
    el.addEventListener("click", () => selectProvider(p.id));
    list.appendChild(el);
  });
}

function selectProvider(id) {
  state.selectedProviderId = id;
  const p = state.providers.find((x) => x.id === id);
  if (!p) return;
  $("provider-form-title").textContent = `Cấu hình: ${p.name}`;
  $("p-id").value = p.id;
  $("p-name").value = p.name || "";
  $("p-api-style").value = p.api_style || "openai_chat";
  $("p-stream").value = String(Boolean(p.stream));
  $("p-timeout").value = p.timeout_sec ?? 60;
  $("p-base-url").value = p.base_url || "";
  $("p-endpoint-path").value = p.endpoint_path || "";
  $("p-model").value = p.model || "";
  $("p-api-key").value = "";
  $("p-clear-key").checked = false;
  $("p-key-status").textContent = p.has_api_key ? `(đã lưu: ${p.api_key_preview})` : "(chưa có key)";
  $("p-user-agent").value = p.user_agent || "";
  $("p-temp").value = p.temperature ?? 0.7;
  $("p-max-tokens").value = p.max_tokens ?? 1200;
  $("p-extra-headers").value = JSON.stringify(p.extra_headers || {}, null, 2);
  $("fetched-models-wrap").classList.add("hidden");
  $("provider-test-result").classList.add("hidden");
  renderProviders();
}

function startNewProvider() {
  state.selectedProviderId = null;
  $("provider-form-title").textContent = "Thêm BYOM Profile mới";
  $("p-id").value = "";
  $("p-name").value = "";
  $("p-api-style").value = "openai_chat";
  $("p-stream").value = "true";
  $("p-timeout").value = 60;
  $("p-base-url").value = "https://";
  $("p-endpoint-path").value = "";
  $("p-model").value = "";
  $("p-api-key").value = "";
  $("p-clear-key").checked = false;
  $("p-key-status").textContent = "(chưa có key)";
  $("p-user-agent").value = "opencode/2.0.22";
  $("p-temp").value = 0.7;
  $("p-max-tokens").value = 1200;
  $("p-extra-headers").value = "{}";
  $("provider-test-result").classList.add("hidden");
  renderProviders();
}

function readProviderForm() {
  let extra = {};
  const rawExtra = $("p-extra-headers").value.trim();
  if (rawExtra) {
    extra = JSON.parse(rawExtra);
    if (typeof extra !== "object" || Array.isArray(extra)) throw new Error("Extra Headers phải là JSON object");
  }
  return {
    name: $("p-name").value.trim(),
    api_style: $("p-api-style").value,
    stream: $("p-stream").value === "true",
    timeout_sec: Number($("p-timeout").value || 60),
    base_url: $("p-base-url").value.trim(),
    endpoint_path: $("p-endpoint-path").value.trim(),
    model: $("p-model").value.trim(),
    api_key: $("p-api-key").value,
    clear_api_key: $("p-clear-key").checked,
    user_agent: $("p-user-agent").value.trim(),
    temperature: Number($("p-temp").value || 0.7),
    max_tokens: Number($("p-max-tokens").value || 1200),
    extra_headers: extra,
  };
}

async function saveProvider(evt) {
  evt.preventDefault();
  const log = $("provider-test-result");
  try {
    const payload = readProviderForm();
    const id = $("p-id").value.trim();
    const data = id
      ? await apiJson(`/api/providers/${encodeURIComponent(id)}`, { method: "PUT", body: JSON.stringify(payload) })
      : await apiJson("/api/providers", { method: "POST", body: JSON.stringify(payload) });
    await loadConfig();
    selectProvider(data.provider.id);
    log.textContent = `Đã lưu profile: ${data.provider.name} (api_style=${data.provider.api_style}, stream=${data.provider.stream}, UA=${data.provider.user_agent})`;
    log.classList.remove("hidden");
  } catch (err) {
    log.textContent = "Lỗi lưu profile: " + err.message;
    log.classList.remove("hidden");
  }
}

async function testSelectedProvider() {
  const out = $("provider-test-result");
  out.textContent = "Đang test kết nối với cấu hình đang hiển thị...";
  out.classList.remove("hidden");
  try {
    const payload = { ...readProviderForm(), id: $("p-id").value.trim() || null };
    const res = await apiJson("/api/providers/test-draft", { method: "POST", body: JSON.stringify(payload) });
    out.textContent = JSON.stringify(res, null, 2);
  } catch (err) {
    out.textContent = "Test lỗi: " + err.message;
  }
}

async function fetchModelsForSelected() {
  const wrap = $("fetched-models-wrap");
  const out = $("provider-test-result");
  try {
    const payload = { ...readProviderForm(), id: $("p-id").value.trim() || null };
    const res = await apiJson("/api/providers/models-draft", { method: "POST", body: JSON.stringify(payload) });
    if (!res.ok) {
      out.textContent = "Không lấy được danh sách model: " + (res.error || "Unknown");
      out.classList.remove("hidden");
      return;
    }
    wrap.innerHTML = "";
    (res.models || []).slice(0, 60).forEach((m) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = m;
      b.addEventListener("click", () => { $("p-model").value = m; });
      wrap.appendChild(b);
    });
    wrap.classList.toggle("hidden", !(res.models && res.models.length));
    out.textContent = `Đã tải ${res.models.length} model từ ${payload.base_url}. Bấm vào tên model ở trên để chọn.`;
    out.classList.remove("hidden");
  } catch (err) {
    out.textContent = "Lỗi lấy danh sách model: " + err.message;
    out.classList.remove("hidden");
  }
}

async function composeWithByom() {
  const brief = $("byom-brief").value.trim();
  if (!brief) return;
  const log = $("byom-stream-log");
  const status = $("byom-stream-status");
  log.textContent = "";
  log.classList.remove("hidden");
  status.textContent = "Đang stream từ BYOM...";
  $("btn-byom-compose").disabled = true;
  try {
    await consumeSse(
      "/api/byom/compose",
      { provider_id: $("studio-provider-select").value, brief, vocal_language: $("gen-lang").value },
      (ev, data) => {
        if (ev === "delta") {
          log.textContent += data.text || "";
          log.scrollTop = log.scrollHeight;
        } else if (ev === "done") {
          const p = data.plan || {};
          if (p.title) $("gen-title").value = p.title;
          if (p.caption) $("gen-caption").value = p.caption;
          if (p.lyrics) $("gen-lyrics").value = String(p.lyrics).replace(/\\n/g, "\n");
          if (p.bpm) $("gen-bpm").value = p.bpm;
          if (p.duration) $("gen-duration").value = p.duration;
          if (p.vocal_language) $("gen-lang").value = p.vocal_language;
          status.textContent = "Đã tự điền Style & Lyrics vào Studio.";
        } else if (ev === "error") {
          status.textContent = "Lỗi BYOM: " + data.error;
        }
      }
    );
  } catch (err) {
    status.textContent = "Lỗi: " + err.message;
  } finally {
    $("btn-byom-compose").disabled = false;
  }
}

async function generateMusic() {
  const log = $("gen-log");
  log.textContent = "Bắt đầu khởi chạy ACE-Step 1.5...\n";
  log.classList.remove("hidden");
  $("btn-generate").disabled = true;
  try {
    await consumeSse(
      "/api/generate",
      {
        title: $("gen-title").value.trim() || "ai-track",
        caption: $("gen-caption").value.trim(),
        lyrics: $("gen-lyrics").value,
        instrumental: $("gen-instrumental").checked,
        bpm: Number($("gen-bpm").value || 92),
        duration: Number($("gen-duration").value || 60),
        vocal_language: $("gen-lang").value,
        seed: Number($("gen-seed").value ?? -1),
        inference_steps: Number($("gen-steps").value || 36),
        lm_model: $("e-lm-model").value,
        dit_config: $("gen-model").value,
        guidance_scale: Number($("gen-cfg").value || 4.5),
        shift: Number($("gen-shift").value || 2.0),
        sampler_mode: $("gen-sampler").value,
        use_cot_caption: $("gen-cot-caption").checked,
        master_preset: $("gen-master").value,
        export_video: $("gen-export-video").checked,
        vocal_gender: $("gen-gender").value,
        vocal_tone: $("gen-tone").value,
        rap_speed: $("gen-rap-speed").value,
        vocal_clarity: $("gen-clarity").value,
        vocal_custom: $("gen-vocal-custom").value.trim(),
        pitch_semitones: Number($("gen-pitch").value || 0),
        speed_factor: Number($("gen-speed-factor").value || 1.0),
      },
      (ev, data) => {
        if (ev === "log") {
          log.textContent += data.line + "\n";
          log.scrollTop = log.scrollHeight;
        } else if (ev === "done") {
          const tr = data.track;
          log.textContent += `\n[HOÀN TẤT] ${tr.dir}\n`;
          const files = [
            { name: tr.mp3, ext: ".mp3", url: tr.mp3_url },
            { name: tr.wav, ext: ".wav", url: tr.wav_url },
            { name: tr.lyrics, ext: ".txt", url: tr.lyrics_url },
          ];
          if (tr.mp4 && tr.mp4_url) {
            files.push({ name: tr.mp4, ext: ".mp4", url: tr.mp4_url });
          }
          selectTrackAndPlay(tr.folder, tr.meta?.title || tr.folder, files[0], files);
          loadLibrary();
        } else if (ev === "error") {
          log.textContent += "\n[LỖI] " + data.error + "\n";
        }
      }
    );
  } catch (err) {
    log.textContent += "\n[LỖI] " + err.message + "\n";
  } finally {
    $("btn-generate").disabled = false;
  }
}

function isAudioExt(ext) {
  return ext === ".mp3" || ext === ".wav";
}

function isVideoExt(ext) {
  return ext === ".mp4";
}

function isTextExt(ext) {
  return ext === ".txt" || ext === ".lrc" || ext === ".json";
}

function selectTrackAndPlay(folder, title, targetFile, files) {
  if (!targetFile || !targetFile.url) return;
  state.playing = { folder, filename: targetFile.name, title, files: files || [] };
  $("player-title").textContent = `${title} — ${targetFile.name}`;
  const ext = targetFile.ext || (targetFile.name.includes(".") ? "." + targetFile.name.split(".").pop().toLowerCase() : "");
  const audio = $("audio-player");
  const video = $("video-player");

  if (isVideoExt(ext)) {
    audio.pause();
    audio.classList.add("hidden");
    video.src = targetFile.url;
    video.classList.remove("hidden");
    video.play().catch(() => {});
  } else {
    video.pause();
    video.classList.add("hidden");
    audio.classList.remove("hidden");
    audio.src = targetFile.url;
    audio.play().catch(() => {});
  }

  const dl = $("btn-download-playing");
  dl.href = targetFile.url;
  dl.download = targetFile.name;
  dl.classList.remove("hidden");

  const isAudio = isAudioExt(ext);
  $("retune-bar").classList.toggle("hidden", !isAudio);
  $("btn-export-karaoke").classList.toggle("hidden", !isAudio);
  $("karaoke-controls").classList.toggle("hidden", !isAudio);
  $("retune-status").textContent = "";
  $("karaoke-status").textContent = "";

  const links = $("player-links");
  links.innerHTML = "";
  (files || []).forEach((f) => {
    const fExt = f.ext || (f.name.includes(".") ? "." + f.name.split(".").pop().toLowerCase() : "");
    if (isAudioExt(fExt) || isVideoExt(fExt)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip" + (f.name === targetFile.name ? " active-chip" : "");
      const icon = isVideoExt(fExt) ? "🎬 " : (f.name === targetFile.name ? "▶ " : "");
      btn.textContent = icon + f.name;
      btn.addEventListener("click", () => selectTrackAndPlay(folder, title, f, files));
      links.appendChild(btn);
    } else if (isTextExt(fExt)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = f.name;
      btn.addEventListener("click", () => openTextInline(folder, f));
      links.appendChild(btn);
    } else {
      const a = document.createElement("a");
      a.href = f.url;
      a.download = f.name;
      a.className = "chip";
      a.textContent = f.name;
      links.appendChild(a);
    }
  });
}

async function openTextInline(folder, fileObj) {
  const viewer = $("player-text-viewer");
  $("player-viewer-name").textContent = `${folder} / ${fileObj.name}`;
  $("player-text-content").textContent = "Đang tải...";
  viewer.classList.remove("hidden");
  try {
    const res = await fetch(fileObj.url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const txt = await res.text();
    state.viewerText = txt;
    $("player-text-content").textContent = txt;
    $("btn-load-lyrics").classList.toggle("hidden", !fileObj.name.toLowerCase().endsWith(".txt"));
  } catch (err) {
    $("player-text-content").textContent = "Lỗi đọc file: " + err.message;
  }
}

async function retunePlayingTrack() {
  if (!state.playing.folder || !state.playing.filename) return;
  const st = $("retune-status");
  const pitch = Number($("retune-pitch").value || 0);
  const speed = Number($("retune-speed").value || 1.0);
  const masterPreset = $("retune-master").value;
  st.textContent = "Đang xử lý Master / Rubberband...";
  $("btn-retune").disabled = true;
  try {
    const res = await apiJson("/api/audio/retune", {
      method: "POST",
      body: JSON.stringify({
        folder: state.playing.folder,
        filename: state.playing.filename,
        pitch_semitones: pitch,
        speed_factor: speed,
        master_preset: masterPreset,
      }),
    });
    st.textContent = `Xong: ${res.mp3}`;
    const lib = await loadLibrary();
    const updated = (lib.tracks || []).find((t) => t.folder === res.folder);
    const files = updated ? updated.files : [{ name: res.mp3, ext: ".mp3", url: res.mp3_url }, { name: res.wav, ext: ".wav", url: res.wav_url }];
    const mp3Obj = files.find((f) => f.name === res.mp3) || { name: res.mp3, ext: ".mp3", url: res.mp3_url };
    selectTrackAndPlay(res.folder, state.playing.title || res.folder, mp3Obj, files);
  } catch (err) {
    st.textContent = "Lỗi: " + err.message;
  } finally {
    $("btn-retune").disabled = false;
  }
}

async function exportKaraokeForPlaying() {
  if (!state.playing.folder || !state.playing.filename) return;
  const st = $("karaoke-status");
  st.textContent = "Đang tách giọng (HDEMUCS) & khớp lời (Whisper)...";
  $("btn-export-karaoke").disabled = true;
  try {
    const res = await apiJson("/api/audio/karaoke", {
      method: "POST",
      body: JSON.stringify({
        folder: state.playing.folder,
        filename: state.playing.filename,
        sync_offset_ms: Number($("karaoke-offset-ms").value || 0),
        lyrics_mode: $("karaoke-mode").value || "matched",
      }),
    });
    const skippedNote = res.skipped_lines ? `, bỏ ${res.skipped_lines} dòng AI không hát` : "";
    const countNote = res.total_lines ? `, ${res.aligned_lines || 0}/${res.total_lines} dòng` : "";
    st.textContent = `Xong: ${res.mp4} (${res.alignment || "auto"}${countNote}${skippedNote})`;
    const lib = await loadLibrary();
    const updated = (lib.tracks || []).find((t) => t.folder === res.folder);
    const files = updated ? updated.files : [{ name: res.mp4, ext: ".mp4", url: res.mp4_url }];
    const mp4Obj = files.find((f) => f.name === res.mp4) || { name: res.mp4, ext: ".mp4", url: res.mp4_url };
    selectTrackAndPlay(res.folder, state.playing.title || res.folder, mp4Obj, files);
  } catch (err) {
    st.textContent = "Lỗi MP4: " + err.message;
  } finally {
    $("btn-export-karaoke").disabled = false;
  }
}

async function loadLibrary() {
  const data = await apiJson("/api/library");
  $("library-meta").textContent = `Thư mục: ${data.output_dir} (${data.tracks.length} bản nhạc)`;
  const list = $("library-list");
  list.innerHTML = "";
  data.tracks.forEach((t) => {
    const el = document.createElement("div");
    el.className = "track-item";

    const top = document.createElement("div");
    top.className = "provider-top";
    top.innerHTML = `
      <strong>${escapeHtml(t.title)}</strong>
      <span class="muted">${t.meta?.bpm ? `${t.meta.bpm} BPM` : ""} ${t.meta?.duration ? `· ${t.meta.duration}s` : ""}</span>
    `;
    el.appendChild(top);

    const filesBar = document.createElement("div");
    filesBar.className = "track-files";
    t.files.forEach((f) => {
      if (isAudioExt(f.ext) || isVideoExt(f.ext)) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "track-file-btn";
        btn.textContent = (isVideoExt(f.ext) ? "🎬 " : "▶ ") + f.name;
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          selectTrackAndPlay(t.folder, t.title, f, t.files);
        });
        filesBar.appendChild(btn);
      } else if (isTextExt(f.ext)) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "track-file-btn text-file";
        btn.textContent = f.name;
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          openTextInline(t.folder, f);
        });
        filesBar.appendChild(btn);
      } else {
        const a = document.createElement("a");
        a.href = f.url;
        a.download = f.name;
        a.textContent = f.name;
        a.addEventListener("click", (e) => e.stopPropagation());
        filesBar.appendChild(a);
      }
    });
    el.appendChild(filesBar);

    el.addEventListener("click", () => {
      const primary = t.files.find((f) => f.url === t.primary_audio_url) || t.files.find((f) => isAudioExt(f.ext));
      if (primary) selectTrackAndPlay(t.folder, t.title, primary, t.files);
    });
    list.appendChild(el);
  });
  return data;
}

async function loadStatus() {
  const st = await apiJson("/api/setup/status");
  state.status = st;
  const pill = $("pill-engine");
  pill.textContent = st.ready ? `Engine: Sẵn sàng (${st.torch?.device || st.gpu_name})` : "Engine: Cần cài đặt";
  pill.className = "pill " + (st.ready ? "ok" : "warn");

  const boxes = [
    ["GPU phát hiện", `${st.gpu_name} (${st.gpu_vendor})`],
    ["ACE-Step 1.5 Repo", st.acestep_present ? st.acestep_dir : "Chưa tải"],
    ["Python Engine", st.acestep_python || "Chưa tạo venv"],
    ["PyTorch & GPU", st.torch?.version ? `${st.torch.version} (gpu_ok=${st.torch.gpu_ok})` : "Chưa cài"],
    ["Checkpoint DiT Turbo", st.checkpoints?.["acestep-v15-turbo"] ? "Đã có" : "Tự tải lần đầu"],
    ["Checkpoint LM 1.7B", st.checkpoints?.["acestep-5Hz-lm-1.7B"] ? "Đã có" : "Tự tải lần đầu"],
  ];
  $("status-grid").innerHTML = boxes
    .map(([k, v]) => `<div class="status-box"><div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v))}</div></div>`)
    .join("");
}

async function autoInstallEngine() {
  const log = $("install-log");
  log.textContent = "Đang bắt đầu Auto-Install...\n";
  log.classList.remove("hidden");
  $("btn-auto-install").disabled = true;
  try {
    await consumeSse("/api/setup/install", null, (ev, data) => {
      if (ev === "log") {
        log.textContent += data.line + "\n";
        log.scrollTop = log.scrollHeight;
      } else if (ev === "done") {
        log.textContent += "\n[XONG] Trạng thái cập nhật.\n";
        loadStatus();
      } else if (ev === "error") {
        log.textContent += "\n[LỖI] " + data.error + "\n";
      }
    });
  } catch (err) {
    log.textContent += "\n[LỖI] " + err.message + "\n";
  } finally {
    $("btn-auto-install").disabled = false;
  }
}

async function loadConfig() {
  const cfg = await apiJson("/api/config");
  state.providers = cfg.providers || [];
  state.activeProviderId = cfg.active_provider_id;
  state.engine = cfg.engine || {};
  $("e-acestep-dir").value = state.engine.acestep_dir || "";
  $("e-output-dir").value = state.engine.output_dir || "";
  $("e-dit-config").value = state.engine.dit_config || "acestep-v15-turbo";
  $("e-lm-model").value = state.engine.lm_model || "acestep-5Hz-lm-1.7B";
  $("e-dtype").value = state.engine.dtype || "bfloat16";
  $("e-offload").checked = Boolean(state.engine.offload_to_cpu);

  renderProviders();
  const target = state.selectedProviderId || state.activeProviderId || state.providers[0]?.id;
  if (target) selectProvider(target);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

window.addEventListener("DOMContentLoaded", async () => {
  initTabs();
  document.querySelectorAll(".chip[data-tag]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const box = $("gen-lyrics");
      box.value = `${box.value.trimEnd()}\n\n${chip.dataset.tag}\n`;
    });
  });
  document.querySelectorAll(".ua-chip").forEach((chip) => {
    chip.addEventListener("click", () => { $("p-user-agent").value = chip.dataset.ua; });
  });
  $("btn-toggle-key").addEventListener("click", () => {
    const inp = $("p-api-key");
    const show = inp.type === "password";
    inp.type = show ? "text" : "password";
    $("btn-toggle-key").textContent = show ? "Ẩn" : "Hiện";
  });
  $("btn-new-provider").addEventListener("click", startNewProvider);
  $("provider-form").addEventListener("submit", saveProvider);
  $("btn-test-provider").addEventListener("click", testSelectedProvider);
  $("btn-fetch-models").addEventListener("click", fetchModelsForSelected);
  $("btn-activate-provider").addEventListener("click", async () => {
    const id = $("p-id").value.trim();
    if (!id) return;
    await apiJson(`/api/providers/${encodeURIComponent(id)}/activate`, { method: "POST" });
    await loadConfig();
  });
  $("btn-delete-provider").addEventListener("click", async () => {
    const id = $("p-id").value.trim();
    if (!id) return;
    await apiJson(`/api/providers/${encodeURIComponent(id)}`, { method: "DELETE" });
    state.selectedProviderId = null;
    await loadConfig();
  });
  $("btn-byom-compose").addEventListener("click", composeWithByom);
  $("btn-generate").addEventListener("click", generateMusic);
  $("gen-model").addEventListener("change", () => {
    const turbo = $("gen-model").value.includes("turbo");
    $("gen-steps").value = turbo ? 8 : 36;
    $("gen-cfg").value = turbo ? 1.0 : 4.5;
    $("gen-shift").value = turbo ? 3.0 : 2.0;
    $("gen-sampler").value = turbo ? "euler" : "heun";
  });
  $("btn-retune").addEventListener("click", retunePlayingTrack);
  $("btn-export-karaoke").addEventListener("click", exportKaraokeForPlaying);
  $("btn-close-viewer").addEventListener("click", () => $("player-text-viewer").classList.add("hidden"));
  $("btn-load-lyrics").addEventListener("click", () => {
    if (state.viewerText) $("gen-lyrics").value = state.viewerText;
  });
  $("btn-refresh-lib").addEventListener("click", loadLibrary);
  $("btn-refresh-status").addEventListener("click", loadStatus);
  $("btn-auto-install").addEventListener("click", autoInstallEngine);
  $("engine-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await apiJson("/api/config/engine", {
      method: "PUT",
      body: JSON.stringify({
        acestep_dir: $("e-acestep-dir").value.trim(),
        output_dir: $("e-output-dir").value.trim(),
        dit_config: $("e-dit-config").value.trim(),
        lm_model: $("e-lm-model").value,
        dtype: $("e-dtype").value,
        offload_to_cpu: $("e-offload").checked,
      }),
    });
    $("engine-save-msg").textContent = "Đã lưu!";
    await loadStatus();
    await loadLibrary();
  });

  await Promise.all([loadConfig(), loadStatus(), loadLibrary()]);
});
