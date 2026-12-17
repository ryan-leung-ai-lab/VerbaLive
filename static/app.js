(() => {
  const toggleBtn = document.getElementById("toggleBtn");
  const toggleBtnText = document.getElementById("toggleBtnText");
  const toggleBtnIcon = document.getElementById("toggleBtnIcon");
  const recordDot = document.getElementById("recordDot");
  const micSelect = document.getElementById("micSelect");
  const langSelect = document.getElementById("langSelect");
  const taskSelect = document.getElementById("taskSelect");
  const settingsToggleBtn = document.getElementById("settingsToggleBtn");
  const settingsPanel = document.getElementById("settingsPanel");

  const backendRadios = document.querySelectorAll('input[name="backend"]');
  const localSettings = document.getElementById("localSettings");
  const cloudSettings = document.getElementById("cloudSettings");
  const localModelSelect = document.getElementById("localModelSelect");
  const localModelDropdownBtn = document.getElementById("localModelDropdownBtn");
  const localModelMenu = document.getElementById("localModelMenu");
  const localDeviceHint = document.getElementById("localDeviceHint");
  const baseUrlInput = document.getElementById("baseUrlInput");
  const apiKeyInput = document.getElementById("apiKeyInput");
  const cloudModelInput = document.getElementById("cloudModelInput");
  const cloudModelDropdownBtn = document.getElementById("cloudModelDropdownBtn");
  const cloudModelMenu = document.getElementById("cloudModelMenu");
  const refreshModelsBtn = document.getElementById("refreshModelsBtn");

  const partialRange = document.getElementById("partialRange");
  const partialVal = document.getElementById("partialVal");
  const silenceRange = document.getElementById("silenceRange");
  const silenceVal = document.getElementById("silenceVal");
  const vadRange = document.getElementById("vadRange");
  const vadVal = document.getElementById("vadVal");

  const engineBadge = document.getElementById("engineBadge");
  const wsBadge = document.getElementById("wsBadge");
  const vadDot = document.getElementById("vadDot");
  const vadLabel = document.getElementById("vadLabel");
  const canvas = document.getElementById("waveformCanvas");
  const ctx = canvas.getContext("2d");

  const transcriptList = document.getElementById("transcriptList");
  const emptyState = document.getElementById("emptyState");
  const partialRow = document.getElementById("partialRow");
  const partialText = document.getElementById("partialText");
  const statsLabel = document.getElementById("statsLabel");

  const copyBtn = document.getElementById("copyBtn");
  const downloadTxtBtn = document.getElementById("downloadTxtBtn");
  const downloadSrtBtn = document.getElementById("downloadSrtBtn");
  const clearBtn = document.getElementById("clearBtn");
  const toastEl = document.getElementById("toast");

  let isStreaming = false;
  let ws = null;
  let audioCtx = null;
  let mediaStream = null;
  let workletNode = null;
  let analyserNode = null;
  let animFrameId = null;
  let segments = [];
  let serverLocalLoaded = false;
  let serverLocalLoadedModel = "";
  let serverLocalDevice = "auto";

  function updateEngineBadge() {
    const backend = getSelectedBackend();
    if (backend === "cloud") {
      const model = cloudModelInput.value.trim() || "whisper-large-v3";
      engineBadge.textContent = `Cloud: ${model}`;
      engineBadge.className = "badge ok";
    } else {
      const model = localModelSelect.value || "large-v3";
      if (serverLocalLoaded && serverLocalLoadedModel === model) {
        engineBadge.textContent = `Local: ${model} (${serverLocalDevice})`;
        engineBadge.className = "badge ok";
      } else {
        engineBadge.textContent = `Local: ${model} (On-demand)`;
        engineBadge.className = "badge warn";
      }
    }
  }

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    setTimeout(() => toastEl.classList.add("hidden"), 2800);
  }

  function getSelectedBackend() {
    const checked = document.querySelector('input[name="backend"]:checked');
    return checked ? checked.value : "local";
  }

  function setSelectedBackend(backend) {
    backendRadios.forEach((r) => {
      r.checked = r.value === backend;
    });
    localSettings.classList.toggle("hidden", backend !== "local");
    cloudSettings.classList.toggle("hidden", backend !== "cloud");
  }

  function buildConfigPayload() {
    return {
      type: "config",
      backend: getSelectedBackend(),
      language: langSelect.value,
      task: taskSelect.value,
      local_model: localModelSelect.value.trim(),
      cloud_model: cloudModelInput.value.trim(),
      base_url: baseUrlInput.value.trim(),
      api_key: apiKeyInput.value.trim(),
      partial_interval_ms: Number(partialRange.value),
      min_silence_ms: Number(silenceRange.value),
      vad_threshold: Number(vadRange.value),
    };
  }

  function sendConfigIfConnected() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(buildConfigPayload()));
    }
  }

  function createCombobox(inputEl, btnEl, menuEl, initialItems = [], onSelect = null) {
    let items = initialItems;

    function render(filterText = "") {
      menuEl.innerHTML = "";
      const q = filterText.trim().toLowerCase();
      const filtered = q
        ? items.filter((it) => it.value.toLowerCase().includes(q) || (it.label && it.label.toLowerCase().includes(q)))
        : items;

      if (filtered.length === 0) {
        const empty = document.createElement("li");
        empty.className = "combobox-empty";
        empty.textContent = items.length === 0 ? "No models loaded (click Refresh or type manually)" : "No matching models";
        menuEl.appendChild(empty);
        return;
      }

      filtered.forEach((it) => {
        const li = document.createElement("li");
        li.className = "combobox-item";
        if (inputEl.value.trim() === it.value) {
          li.classList.add("active");
        }
        const nameSpan = document.createElement("span");
        nameSpan.textContent = it.value;
        li.appendChild(nameSpan);
        if (it.label) {
          const hintSpan = document.createElement("span");
          hintSpan.className = "hint";
          hintSpan.textContent = it.label;
          li.appendChild(hintSpan);
        }
        li.addEventListener("mousedown", (e) => {
          e.preventDefault();
          inputEl.value = it.value;
          close();
          if (onSelect) onSelect(it.value);
        });
        menuEl.appendChild(li);
      });
    }

    function open(showAll = true) {
      render(showAll ? "" : inputEl.value);
      menuEl.classList.remove("hidden");
    }

    function close() {
      menuEl.classList.add("hidden");
    }

    btnEl.addEventListener("click", (e) => {
      e.stopPropagation();
      if (menuEl.classList.contains("hidden")) {
        open(true);
      } else {
        close();
      }
    });

    inputEl.addEventListener("focus", () => open(true));
    inputEl.addEventListener("input", () => open(false));

    document.addEventListener("click", (e) => {
      if (!menuEl.contains(e.target) && e.target !== inputEl && e.target !== btnEl) {
        close();
      }
    });

    return {
      setItems(newItems) {
        items = newItems.map((it) => (typeof it === "string" ? { value: it } : it));
        if (!menuEl.classList.contains("hidden")) {
          render("");
        }
      },
      close,
    };
  }

  const localModelCombo = createCombobox(
    localModelSelect,
    localModelDropdownBtn,
    localModelMenu,
    [
      { value: "large-v3", label: "Best accuracy" },
      { value: "large-v3-turbo", label: "Fast" },
      { value: "distil-large-v3", label: "Distilled EN" },
      { value: "medium", label: "Medium" },
      { value: "small", label: "Small" },
      { value: "base", label: "Base" },
    ],
    () => {
      updateEngineBadge();
      sendConfigIfConnected();
    }
  );

  const cloudModelCombo = createCombobox(
    cloudModelInput,
    cloudModelDropdownBtn,
    cloudModelMenu,
    [],
    () => {
      updateEngineBadge();
      sendConfigIfConnected();
    }
  );

  async function fetchCloudModels(silent = false) {
    const baseUrl = baseUrlInput.value.trim();
    if (!baseUrl) return;
    if (refreshModelsBtn) refreshModelsBtn.disabled = true;
    try {
      const res = await fetch("/api/cloud/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          base_url: baseUrl,
          api_key: apiKeyInput.value.trim() || null,
        }),
      });
      const data = await res.json();
      if (Array.isArray(data.models) && data.models.length > 0) {
        cloudModelCombo.setItems(data.models);
        if (!cloudModelInput.value.trim()) {
          cloudModelInput.value = data.models[0];
          updateEngineBadge();
          sendConfigIfConnected();
        }
        if (!silent) showToast(`Loaded ${data.models.length} model(s) from /v1/models`);
      } else {
        cloudModelCombo.setItems([]);
        if (!silent) {
          showToast(data.error ? `Model list error: ${data.error}` : "No models returned from /v1/models");
        }
      }
    } catch (err) {
      if (!silent) showToast(`Failed to fetch models: ${err.message}`);
    } finally {
      if (refreshModelsBtn) refreshModelsBtn.disabled = false;
    }
  }

  async function loadServerConfig() {
    try {
      const res = await fetch("/api/health");
      const health = await res.json();
      const cfgRes = await fetch("/api/config");
      const cfg = await cfgRes.json();

      setSelectedBackend(cfg.backend || "local");
      localModelSelect.value = cfg.local_model || "large-v3";
      baseUrlInput.value = cfg.openai_base_url || "https://api.openai.com/v1";
      cloudModelInput.value = cfg.cloud_model || "whisper-large-v3";
      partialRange.value = cfg.partial_interval_ms || 900;
      partialVal.textContent = `${partialRange.value} ms`;
      silenceRange.value = cfg.min_silence_ms || 600;
      silenceVal.textContent = `${silenceRange.value} ms`;
      vadRange.value = cfg.vad_threshold || 0.5;
      vadVal.textContent = Number(vadRange.value).toFixed(2);

      if (Array.isArray(cfg.languages) && cfg.languages.length > 0) {
        const prevLang = langSelect.value || "auto";
        langSelect.innerHTML = "";
        cfg.languages.forEach((lang) => {
          const opt = document.createElement("option");
          opt.value = lang.code;
          opt.textContent = lang.name;
          langSelect.appendChild(opt);
        });
        langSelect.value = prevLang;
      }

      serverLocalLoaded = Boolean(health.local.loaded);
      serverLocalLoadedModel = health.local.model || "";
      serverLocalDevice = health.local.device || "auto";
      localDeviceHint.textContent = `Device: ${health.local.device} (${health.local.compute_type})`;
      updateEngineBadge();

      if (cfg.backend === "cloud" && baseUrlInput.value.trim()) {
        fetchCloudModels(true);
      }
    } catch (err) {
      engineBadge.textContent = "Engine: Unavailable";
      engineBadge.className = "badge warn";
    }
  }

  async function populateMicrophones() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const audioInputs = devices.filter((d) => d.kind === "audioinput");
      const prev = micSelect.value;
      micSelect.innerHTML = "";
      if (audioInputs.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Default Microphone";
        micSelect.appendChild(opt);
        return;
      }
      audioInputs.forEach((dev, idx) => {
        const opt = document.createElement("option");
        opt.value = dev.deviceId;
        opt.textContent = dev.label || `Microphone ${idx + 1}`;
        micSelect.appendChild(opt);
      });
      if (prev) micSelect.value = prev;
    } catch {
      // Ignore permission errors before first stream start
    }
  }

  function formatSec(sec) {
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(1).padStart(4, "0");
    return `${String(m).padStart(2, "0")}:${s}`;
  }

  function formatSrtTime(sec) {
    const hrs = Math.floor(sec / 3600);
    const mins = Math.floor((sec % 3600) / 60);
    const secs = Math.floor(sec % 60);
    const ms = Math.round((sec - Math.floor(sec)) * 1000);
    return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
  }

  function appendFinalSegment(seg) {
    emptyState.classList.add("hidden");
    partialRow.classList.add("hidden");
    partialText.textContent = "";

    segments.push(seg);
    statsLabel.textContent = `${segments.length} segment${segments.length === 1 ? "" : "s"}`;

    const el = document.createElement("div");
    el.className = "segment-item";

    const meta = document.createElement("div");
    meta.className = "segment-meta";
    meta.textContent = `${formatSec(seg.start)} → ${formatSec(seg.end)}`;

    if (seg.language) {
      const langPill = document.createElement("span");
      langPill.className = "lang-pill";
      langPill.textContent = seg.language;
      meta.appendChild(langPill);
    }

    const textEl = document.createElement("div");
    textEl.className = "segment-text";
    textEl.textContent = seg.text;

    el.appendChild(meta);
    el.appendChild(textEl);
    transcriptList.appendChild(el);
    transcriptList.scrollTop = transcriptList.scrollHeight;
  }

  function drawIdleWaveform() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#263042";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, canvas.height / 2);
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }

  function startWaveformLoop() {
    const bufferLength = analyserNode.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    const render = () => {
      if (!isStreaming) return;
      animFrameId = requestAnimationFrame(render);
      analyserNode.getByteTimeDomainData(dataArray);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#3b82f6";
      ctx.beginPath();

      const sliceWidth = canvas.width / bufferLength;
      let x = 0;
      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * canvas.height) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.lineTo(canvas.width, canvas.height / 2);
      ctx.stroke();
    };
    render();
  }

  async function startStreaming() {
    try {
      const constraints = {
        audio: {
          deviceId: micSelect.value ? { exact: micSelect.value } : undefined,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      };

      mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
      await populateMicrophones();

      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${protocol}//${window.location.host}/ws/transcribe`);
      ws.binaryType = "arraybuffer";

      ws.onopen = async () => {
        wsBadge.textContent = "WS: Connected";
        wsBadge.className = "badge ok";
        sendConfigIfConnected();

        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        await audioCtx.audioWorklet.addModule("/static/pcm-processor.js");

        const source = audioCtx.createMediaStreamSource(mediaStream);
        analyserNode = audioCtx.createAnalyser();
        analyserNode.fftSize = 1024;

        workletNode = new AudioWorkletNode(audioCtx, "pcm16-processor");
        workletNode.port.onmessage = (event) => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(event.data.pcm);
          }
        };

        source.connect(analyserNode);
        source.connect(workletNode);
        // Connect worklet to destination silently so Chrome keeps processing
        const silentGain = audioCtx.createGain();
        silentGain.gain.value = 0;
        workletNode.connect(silentGain);
        silentGain.connect(audioCtx.destination);

        isStreaming = true;
        toggleBtn.classList.add("streaming");
        toggleBtnText.textContent = "Stop Streaming";
        toggleBtnIcon.textContent = "■";
        recordDot.classList.add("recording");
        vadLabel.textContent = "Listening...";
        startWaveformLoop();
      };

      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "vad") {
          vadDot.classList.toggle("active", Boolean(msg.is_speech));
          vadLabel.textContent = msg.is_speech ? "Speech detected" : "Listening...";
        } else if (msg.type === "partial") {
          emptyState.classList.add("hidden");
          partialText.textContent = msg.text;
          partialRow.classList.remove("hidden");
          transcriptList.scrollTop = transcriptList.scrollHeight;
        } else if (msg.type === "final") {
          appendFinalSegment(msg);
        } else if (msg.type === "config_ack") {
          updateEngineBadge();
        } else if (msg.type === "error") {
          showToast(`Error: ${msg.message}`);
        }
      };

      ws.onclose = () => {
        wsBadge.textContent = "WS: Disconnected";
        wsBadge.className = "badge";
        if (isStreaming) stopStreaming();
      };

      ws.onerror = () => {
        showToast("WebSocket connection error.");
      };
    } catch (err) {
      showToast(`Microphone error: ${err.message}`);
      stopStreaming();
    }
  }

  function stopStreaming() {
    isStreaming = false;
    if (animFrameId) cancelAnimationFrame(animFrameId);
    drawIdleWaveform();

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "flush" }));
      setTimeout(() => {
        if (ws) {
          ws.close();
          ws = null;
        }
      }, 400);
    }

    if (workletNode) {
      workletNode.disconnect();
      workletNode = null;
    }
    if (audioCtx) {
      audioCtx.close();
      audioCtx = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }

    toggleBtn.classList.remove("streaming");
    toggleBtnText.textContent = "Start Streaming";
    toggleBtnIcon.textContent = "●";
    recordDot.classList.remove("recording");
    vadDot.classList.remove("active");
    vadLabel.textContent = "Idle";
  }

  // Event listeners
  toggleBtn.addEventListener("click", () => {
    if (isStreaming) stopStreaming();
    else startStreaming();
  });

  settingsToggleBtn.addEventListener("click", () => {
    settingsPanel.classList.toggle("hidden");
  });

  backendRadios.forEach((r) => {
    r.addEventListener("change", () => {
      setSelectedBackend(r.value);
      updateEngineBadge();
      sendConfigIfConnected();
      if (r.value === "cloud") {
        fetchCloudModels(true);
      }
    });
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      baseUrlInput.value = btn.dataset.url;
      cloudModelInput.value = btn.dataset.model;
      updateEngineBadge();
      sendConfigIfConnected();
      fetchCloudModels(true);
      showToast(`Preset applied: ${btn.textContent}`);
    });
  });

  if (refreshModelsBtn) {
    refreshModelsBtn.addEventListener("click", () => fetchCloudModels(false));
  }

  [baseUrlInput, apiKeyInput].forEach((el) => {
    el.addEventListener("change", () => {
      sendConfigIfConnected();
      if (getSelectedBackend() === "cloud") {
        fetchCloudModels(true);
      }
    });
  });

  localModelSelect.addEventListener("input", () => {
    updateEngineBadge();
    sendConfigIfConnected();
  });

  localModelSelect.addEventListener("change", () => {
    updateEngineBadge();
    sendConfigIfConnected();
  });

  cloudModelInput.addEventListener("input", () => {
    updateEngineBadge();
    sendConfigIfConnected();
  });

  [langSelect, taskSelect, cloudModelInput].forEach(
    (el) => el.addEventListener("change", sendConfigIfConnected)
  );

  partialRange.addEventListener("input", () => {
    partialVal.textContent = `${partialRange.value} ms`;
    sendConfigIfConnected();
  });
  silenceRange.addEventListener("input", () => {
    silenceVal.textContent = `${silenceRange.value} ms`;
    sendConfigIfConnected();
  });
  vadRange.addEventListener("input", () => {
    vadVal.textContent = Number(vadRange.value).toFixed(2);
    sendConfigIfConnected();
  });

  copyBtn.addEventListener("click", async () => {
    const text = segments.map((s) => s.text).join("\n");
    if (!text) return showToast("Nothing to copy.");
    await navigator.clipboard.writeText(text);
    showToast("Copied transcript to clipboard.");
  });

  function downloadFile(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  downloadTxtBtn.addEventListener("click", () => {
    if (!segments.length) return showToast("Nothing to export.");
    const content = segments.map((s) => s.text).join("\n");
    downloadFile("transcript.txt", content);
  });

  downloadSrtBtn.addEventListener("click", () => {
    if (!segments.length) return showToast("Nothing to export.");
    const srt = segments
      .map(
        (s, i) =>
          `${i + 1}\n${formatSrtTime(s.start)} --> ${formatSrtTime(s.end)}\n${s.text}\n`
      )
      .join("\n");
    downloadFile("transcript.srt", srt);
  });

  clearBtn.addEventListener("click", () => {
    segments = [];
    transcriptList.querySelectorAll(".segment-item").forEach((n) => n.remove());
    emptyState.classList.remove("hidden");
    partialRow.classList.add("hidden");
    statsLabel.textContent = "0 segments";
  });

  drawIdleWaveform();
  loadServerConfig();
  populateMicrophones();
})();
