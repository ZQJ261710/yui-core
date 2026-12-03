const modelStatus = document.querySelector("#model-status");
const audioStatus = document.querySelector("#audio-status");
const player = document.querySelector("#player");
const byId = id => document.getElementById(id);
const form = byId("speech-form");
const phrase = byId("phrase");
const speak = byId("speak");
const mic = byId("mic-btn");
const voiceTranscript = byId("voice-transcript");
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const action = byId("action");
const autoToggle = byId("auto-tts-toggle");
const modeToggle = byId("mode-toggle");
const sleepToggle = byId("sleep-toggle");
const historyToggle = byId("history-toggle");
const drawer = byId("history-drawer");
const historyList = byId("history-list");
const replay = byId("replay-btn");
const pending = byId("pending-actions");
const watch = byId("watch-now-btn");
const autoKey = "yui.live2d.autoTTS";
const renderedIds = new Set();
const sourceLabels = new Map(Object.entries({
  live2d: "海边小屋", live2d_voice: "海边小屋语音", webui: "控制台", discord: "Discord",
  proactive: "主动搭话", screen_watch: "主动看屏", voice_greet: "语音连线",
  reminder: "定时提醒", ptt: "桌面语音", mutter: "梦话"
}));
let context, analyser, samples, ttsAbortController, audioUrl, currentModel;
let autoTTS = true;
try { autoTTS = localStorage.getItem(autoKey) !== "false"; } catch { /* Storage is optional. */ }
let auditionMode = false;
let isSleeping = false;
let lastMessageId = 0;
let lastReplyText = "";
let pollInFlight = false;
let pendingSyncMessageId = 0;
let voiceSession;
let useBrowserStt = true;
let sttLanguage = "zh-CN";
let voiceConfigRequest;

function openMouth() {
  if (!analyser || player.paused || player.ended || player.muted || !player.volume) return 0;
  analyser.getFloatTimeDomainData(samples);
  let energy = 0;
  for (const sample of samples) energy += sample * sample;
  return Math.min(1, Math.max(0, (Math.sqrt(energy / samples.length) - 0.008) * 7));
}

function loadScript(name) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "/live2d/runtime/" + name;
    script.onload = resolve;
    script.onerror = () => {
      byId("runtime-help").hidden = false;
      reject(new Error("无法加载运行库：" + name));
    };
    document.head.append(script);
  });
}

function bindLipSync(model) {
  const internal = model.internalModel;
  const params = Array.from(internal.coreModel.getModel().parameters.ids);
  const declared = internal.settings.getLipSyncParameters() || [];
  let indices = declared.map(id => params.indexOf(id)).filter(index => index >= 0);
  if (!indices.length && params.includes("ParamMouthOpenY")) indices = [params.indexOf("ParamMouthOpenY")];
  if (!indices.length) return false;
  internal.on("beforeModelUpdate", () => {
    const value = openMouth();
    for (const index of indices) internal.coreModel.setParameterValueByIndex(index, value);
  });
  return true;
}

const picker = byId("character");
const importHelp = byId("import-help");
const diagnostics = byId("diagnostics");
const storageKey = "yui.live2d.character";
const frames = new Map(Object.entries({ "same-sister": [2.45, 0.46], kamiyahakuko: [1.9, 0.46], jian: [1.9, 0.46] }));
const builtinSlots = new Map([["same-sister", "Same Sister"], ["kamiyahakuko", "Kamiyahakuko"], ["jian", "Jian"]]);
const modelRevisions = new Map();
const dispose = model => model.destroy({ texture: true, baseTexture: true });
const catalogUrl = "/api/live2d/models";
let models = [];
let current;
let avatar;
let loadingCharacter = false;
let selectionVersion = 0;
const runtimeScripts = ["live2dcubismcore.min.js", "pixi.min.js", "cubism4.min.js"];
let loadedScripts = 0;

async function initAvatar() {
  while (loadedScripts < runtimeScripts.length) {
    await loadScript(runtimeScripts[loadedScripts]);
    loadedScripts++;
  }
  byId("runtime-help").hidden = true;
  const view = byId("avatar");
  const viewport = byId("viewport");
  if (!PIXI.utils.isWebGLSupported()) throw new Error("WebGL 不可用，请检查浏览器图形加速。");
  const app = new PIXI.Application({
    view, backgroundAlpha: 0, antialias: true, autoDensity: true,
    resolution: Math.min(devicePixelRatio, 2)
  });
  const portrait = byId("portrait");
  function fit() {
    const { clientWidth: width, clientHeight: height } = viewport;
    app.renderer.resize(width, height);
    if (!current) return;
    const narrow = width <= 640;
    const fullHeight = Math.min(portrait.clientHeight, width) * current.zoom;
    current.model.scale.set(fullHeight / current.height);
    current.model.position.set(width * (narrow ? 0.53 : 0.60), portrait.offsetTop + fullHeight * current.offset);
    viewport.style.setProperty("--fade-start", (portrait.offsetTop + portrait.clientHeight - 18) + "px");
  }
  fit();
  const observer = new ResizeObserver(fit);
  observer.observe(viewport);
  observer.observe(portrait);
  return { app, fit, view };
}

function saveCharacter(id) {
  try {
    if (id) localStorage.setItem(storageKey, id);
    else localStorage.removeItem(storageKey);
  } catch { /* Storage is optional. */ }
}

function clearCharacter() {
  if (current) dispose(current.model);
  current = currentModel = null;
  byId("credit").replaceChildren();
  byId("avatar").setAttribute("aria-label", "Live2D 角色");
}

function showCredit(info) {
  let link;
  try { link = new URL(info.link); } catch { /* The author link is optional. */ }
  const safeLink = link && ["http:", "https:"].includes(link.protocol);
  const credit = element(safeLink ? "a" : "span", "Live2D 模型：" + (info.author || info.name));
  if (safeLink) credit.href = link.href;
  byId("credit").replaceChildren(credit);
}

async function selectCharacter() {
  selectionVersion++;
  updateDeleteButton();
  if (loadingCharacter) return;
  loadingCharacter = true;
  try {
    while (true) {
      const version = selectionVersion;
      const id = picker.value;
      const revision = modelRevisions.get(id);
      diagnostics.classList.remove("ready");
      if (current && (!models.some(info => info.id === current.id) ||
          (current.id === id && current.revision !== revision))) clearCharacter();
      if (!id) {
        modelStatus.textContent = "尚未导入模型";
        break;
      }
      if (current?.id === id) {
        modelStatus.textContent = current.status;
        diagnostics.classList.toggle("ready", current.hasMouth);
        saveCharacter(id);
        break;
      }
      modelStatus.textContent = "正在加载角色…";
      let model;
      try {
        avatar ??= await initAvatar();
        if (version !== selectionVersion) continue;
        const info = await apiJson("/api/live2d/model?id=" + encodeURIComponent(id));
        if (version !== selectionVersion) continue;
        const url = new URL(info.url, location.href);
        if (revision) url.searchParams.set("_live2d_revision", revision);
        model = await PIXI.live2d.Live2DModel.from(url.href, { autoInteract: false });
        if (version !== selectionVersion) { dispose(model); continue; }
        model.anchor.set(0.5);
        const hasMouth = bindLipSync(model);
        const [zoom, offset] = frames.get(id) || [1.9, 0.46];
        const height = model.getLocalBounds().height;
        const status = hasMouth ? "模型已加载 · 口型可用" : "未找到嘴部开合参数，仍可试听。";
        clearCharacter();
        current = { id, revision, model, height, zoom, offset, status, hasMouth };
        currentModel = model;
        avatar.app.stage.addChild(model);
        avatar.fit();
        avatar.view.setAttribute("aria-label", info.name + " Live2D 角色");
        showCredit(info);
        modelStatus.textContent = status;
        diagnostics.classList.toggle("ready", hasMouth);
        saveCharacter(id);
        break;
      } catch (error) {
        if (model === current?.model && model) clearCharacter();
        else if (model) dispose(model);
        if (version !== selectionVersion) continue;
        modelStatus.textContent = "模型加载失败 · " + error.message;
        if (current) {
          picker.value = current.id;
          saveCharacter(current.id);
        }
        break;
      }
    }
  } finally {
    loadingCharacter = false;
    updateDeleteButton();
  }
}

async function apiJson(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || response.statusText || String(response.status));
  }
  return response.json();
}

async function syncVoiceConfig() {
  voiceConfigRequest?.abort();
  const request = new AbortController();
  voiceConfigRequest = request;
  const timeout = setTimeout(() => request.abort(), 3000);
  try {
    const cfg = await apiJson("/api/config", { signal: request.signal });
    if (request.signal.aborted) return;
    const language = cfg.voice?.stt_language?.trim() || "zh";
    const languageTags = new Map([["zh", "zh-CN"], ["en", "en-US"], ["ja", "ja-JP"]]);
    useBrowserStt = cfg.voice?.web_browser_stt !== false;
    sttLanguage = languageTags.get(language.toLowerCase()) ?? language;
  } catch {
    // Keep the last known configuration or the defaults.
  } finally {
    clearTimeout(timeout);
    if (voiceConfigRequest === request) voiceConfigRequest = null;
  }
}

function postJson(body) {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

const importModal = byId("import-modal");
const importForm = byId("import-form");
const importFields = byId("import-fields");
const importMode = byId("import-mode");
const importSlot = byId("import-slot");
const importName = byId("import-name");
const importId = byId("import-id");
const importFile = byId("import-file");
const importDropzone = byId("import-dropzone");
const importStatus = byId("import-status");
const deleteModel = byId("delete-model-btn");
let selectedFile;
let importOpener;
let modelBusy = false;

function updateDeleteButton() {
  const custom = models.some(info => info.id === picker.value && info.custom === true);
  deleteModel.hidden = !custom;
  deleteModel.disabled = !custom || modelBusy;
}

function updateImportMode() {
  const overwrite = importMode.value === "overwrite";
  byId("import-slot-field").hidden = !overwrite;
  importSlot.disabled = !overwrite;
  byId("import-id-field").hidden = overwrite;
  importId.disabled = overwrite;
  importName.required = !overwrite;
  byId("import-name-label").textContent = overwrite ? "显示名称（可选）" : "显示名称（必填）";
}

function setModelBusy(busy) {
  modelBusy = busy;
  picker.disabled = busy || !models.length;
  importFields.disabled = byId("import-submit").disabled = busy;
  updateDeleteButton();
}

async function refreshCatalog(preferredId) {
  const catalog = await apiJson(catalogUrl);
  models = catalog.models;
  picker.replaceChildren(...models.map(info => new Option(info.name, info.id)));
  picker.value = models.some(info => info.id === preferredId) ? preferredId : catalog.default;
  if (!picker.value && models.length) picker.selectedIndex = 0;
  picker.disabled = modelBusy || !models.length;
  importHelp.hidden = Boolean(models.length);
  const slots = new Map(builtinSlots);
  for (const info of models) slots.set(info.id, info.name);
  importSlot.replaceChildren(...Array.from(slots, ([id, name]) => new Option(name + " · " + id, id)));
  saveCharacter(picker.value);
  void selectCharacter();
}

function openImport(event) {
  importOpener = event.currentTarget;
  importModal.hidden = false;
  if (Array.from(importSlot.options).some(option => option.value === picker.value)) importSlot.value = picker.value;
  importModal.showModal();
}

function selectImportFile(file) {
  selectedFile = undefined;
  byId("import-file-info").textContent = "尚未选择文件";
  if (file && !/\.(zip|rar)$/i.test(file.name)) {
    importFile.value = "";
    importStatus.textContent = "请选择 .zip 或 .rar 压缩包。";
    return;
  }
  selectedFile = file;
  if (file) {
    const size = file.size < 1024 ? file.size + " B" :
      file.size < 1024 ** 2 ? (file.size / 1024).toFixed(1) + " KB" : (file.size / 1024 ** 2).toFixed(1) + " MB";
    byId("import-file-info").textContent = file.name + " · " + size;
  }
  importStatus.textContent = "";
}

async function changeCatalog(request, { importing }) {
  const action = importing ? "导入" : "删除";
  setModelBusy(true);
  importStatus.textContent = importing ? "正在上传并导入模型…" : "正在删除角色…";
  try {
    const data = await request();
    const id = importing ? data.model.id : undefined;
    if (importing) {
      modelRevisions.set(id, String(Date.now()));
      saveCharacter(id);
      importForm.reset();
      updateImportMode();
      selectImportFile();
    }
    try {
      await refreshCatalog(id);
    } catch (error) {
      diagnostics.classList.remove("ready");
      if (!importing) clearCharacter();
      modelStatus.textContent = action + "成功，但角色目录刷新失败 · " + error.message;
      importStatus.textContent = modelStatus.textContent;
      return;
    }
    importStatus.textContent = "";
    if (importModal.open) importModal.close();
  } catch (error) {
    importStatus.textContent = action + "失败 · " + error.message;
  } finally {
    setModelBusy(false);
  }
}

byId("import-modal-btn").addEventListener("click", openImport);
byId("import-help-btn").addEventListener("click", openImport);
byId("import-close").addEventListener("click", () => importModal.close());
importModal.addEventListener("click", event => {
  if (event.target === importModal) importModal.close();
});
importModal.addEventListener("close", () => {
  importModal.hidden = true;
  ((importOpener && !importOpener.closest("[hidden]")) ? importOpener : byId("import-modal-btn")).focus();
});
importMode.addEventListener("change", updateImportMode);
importFile.addEventListener("change", () => selectImportFile(importFile.files[0]));
importDropzone.addEventListener("dragover", event => {
  event.preventDefault();
  event.dataTransfer.dropEffect = modelBusy ? "none" : "copy";
  if (!modelBusy) importDropzone.classList.add("dragging");
});
importDropzone.addEventListener("dragleave", event => {
  if (!importDropzone.contains(event.relatedTarget)) importDropzone.classList.remove("dragging");
});
importDropzone.addEventListener("drop", event => {
  event.preventDefault();
  importDropzone.classList.remove("dragging");
  if (modelBusy) return;
  importFile.value = "";
  if (event.dataTransfer.files.length !== 1) {
    selectImportFile();
    importStatus.textContent = "每次请选择一个压缩包。";
    return;
  }
  selectImportFile(event.dataTransfer.files[0]);
});
importForm.addEventListener("submit", event => {
  event.preventDefault();
  if (modelBusy) return;
  const overwrite = importMode.value === "overwrite";
  const id = overwrite ? importSlot.value : importId.value;
  const name = importName.value.trim();
  if (!overwrite && !name) {
    importStatus.textContent = "请输入显示名称。";
    importName.focus();
    return;
  }
  if (!overwrite && id && (builtinSlots.has(id) || models.some(info => info.id === id))) {
    importStatus.textContent = "该角色 ID 已存在，请更换 ID 或选择覆盖已有角色槽位。";
    importId.focus();
    return;
  }
  if (!selectedFile) {
    importStatus.textContent = "请先选择 ZIP 或 RAR 压缩包。";
    importFile.focus();
    return;
  }
  const body = new FormData();
  body.append("file", selectedFile);
  body.append("model_id", id);
  body.append("name", name);
  body.append("author", byId("import-author").value.trim());
  body.append("link", byId("import-link").value.trim());
  void changeCatalog(() => apiJson("/api/live2d/import", { method: "POST", body }), { importing: true });
});
deleteModel.addEventListener("click", () => {
  const selected = models.find(info => info.id === picker.value && info.custom === true);
  if (modelBusy || !selected || !window.confirm("确定删除自定义角色「" + selected.name + "」？")) return;
  void changeCatalog(() => apiJson(catalogUrl + "/" + encodeURIComponent(selected.id), { method: "DELETE" }), { importing: false });
});
picker.addEventListener("change", selectCharacter);
let savedCharacter;
try { savedCharacter = localStorage.getItem(storageKey); } catch { /* Storage is optional. */ }
setModelBusy(true);
refreshCatalog(savedCharacter).catch(error => {
  modelStatus.textContent = "角色目录加载失败 · " + error.message;
  importHelp.hidden = false;
  importSlot.replaceChildren(...Array.from(builtinSlots, ([id, name]) => new Option(name + " · " + id, id)));
}).finally(() => setModelBusy(false));

function reportError(error) {
  audioStatus.textContent = "请求失败 · " + error.message;
}

function resumeAudio() {
  context?.resume().catch(() => {});
}

function prepareAudio() {
  if (!context) {
    context = new AudioContext();
    analyser = context.createAnalyser();
    analyser.fftSize = 1024;
    samples = new Float32Array(analyser.fftSize);
    context.createMediaElementSource(player).connect(analyser);
    analyser.connect(context.destination);
  }
  resumeAudio();
}

player.addEventListener("play", resumeAudio);

function playMicCue(kind) {
  try {
    prepareAudio();
    const frequencies = { start: [587, 880], stop: [659, 440], error: [310] }[kind];
    const duration = kind === "error" ? 0.09 : 0.055;
    const start = context.currentTime;
    frequencies.forEach((frequency, index) => {
      const time = start + index * duration;
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      oscillator.frequency.value = frequency;
      gain.gain.setValueAtTime(0, time);
      gain.gain.linearRampToValueAtTime(0.055, time + 0.01);
      gain.gain.linearRampToValueAtTime(0, time + duration);
      oscillator.connect(gain).connect(context.destination);
      oscillator.start(time);
      oscillator.stop(time + duration);
    });
  } catch { /* Audio cues are optional. */ }
}

function splitSpeechSentences(text) {
  const cleaned = text.replace(
    /\*?(?:（(?:[^（）()\r\n]|（[^（）()\r\n]*）|\([^（）()\r\n]*\))*）|\((?:[^（）()\r\n]|（[^（）()\r\n]*）|\([^（）()\r\n]*\))*\))\*?/g,
    group => !group.startsWith("*") && /[（(]/.test(group.slice(1)) ? group : ""
  );
  const parts = cleaned.match(/[^。！？!?；;\r\n]*[。！？!?；;]+|[^。！？!?；;\r\n]+/g) ?? [];
  const sentences = [];
  let fragment = "";
  for (const part of parts) {
    const sentence = part.trim();
    if (!sentence) continue;
    fragment = fragment ? fragment + " " + sentence : sentence;
    if ([...fragment.replace(/[。！？!?；;\s]/g, "")].length < 8) continue;
    sentences.push(fragment);
    fragment = "";
  }
  if (fragment && sentences.length) sentences[sentences.length - 1] += " " + fragment;
  else if (/[^。！？!?；;\s]/.test(fragment)) sentences.push(fragment);
  return sentences;
}

async function fetchTtsBlob(sentence, signal) {
  const response = await fetch("/api/tts/preview", { ...postJson({ text: sentence }), signal });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || "语音服务暂时不可用");
  }
  return response.blob();
}

function clearSpeechAudio() {
  player.pause();
  player.hidden = true;
  player.removeAttribute("src");
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = null;
  player.load();
}

function stopSpeech() {
  ttsAbortController?.abort();
  ttsAbortController = null;
  if (audioUrl) clearSpeechAudio();
}

async function speakText(text, { userInitiated = false } = {}) {
  if (voiceSession) return;
  stopSpeech();
  const sentences = splitSpeechSentences(text ?? "");
  if (!sentences.length) {
    audioStatus.textContent = "没有可播报的文本。";
    return;
  }
  const controller = new AbortController();
  ttsAbortController = controller;
  const { signal } = controller;
  let index = 0;
  let nextAudio;

  function prefetch(sentence) {
    // Keep a failed prefetch queued until the current sentence finishes.
    return fetchTtsBlob(sentence, signal).then(blob => ({ blob }), error => ({ error }));
  }

  function playbackFailed(error) {
    if (signal.aborted) return;
    stopSpeech();
    audioStatus.textContent = "语音播放失败 · " + error.message;
  }

  async function playNext() {
    let clipUrl;
    try {
      const { blob, error } = await nextAudio;
      if (signal.aborted) return;
      if (error) throw error;
      audioUrl = clipUrl = URL.createObjectURL(blob);
      player.src = clipUrl;
      player.hidden = false;
      const playing = player.play();
      const next = sentences[++index];
      nextAudio = next ? prefetch(next) : null;
      await playing;
    } catch (error) {
      if (signal.aborted) return;
      if (error.name === "NotAllowedError" && clipUrl && audioUrl === clipUrl) {
        if (player.paused) audioStatus.textContent = userInitiated
          ? "浏览器阻止了自动播放，点击播放控件继续。"
          : "语音已备好，点击播放控件后即可自动朗读。";
        return;
      }
      if (error.name === "AbortError" && clipUrl && audioUrl === clipUrl && player.paused) {
        audioStatus.textContent = "播报已暂停。";
        return;
      }
      playbackFailed(error);
    }
  }

  player.addEventListener("playing", () => {
    if (audioUrl && !player.paused) audioStatus.textContent = "🔊 正在播报…";
  }, { signal });
  player.addEventListener("error", () => {
    if (audioUrl && player.error) playbackFailed(new Error(player.error.message || "无法读取语音音频"));
  }, { signal });
  player.addEventListener("ended", () => {
    if (!audioUrl || !player.ended) return;
    clearSpeechAudio();
    if (nextAudio) {
      void playNext();
    } else {
      stopSpeech();
      audioStatus.textContent = "播报完成。";
    }
  }, { signal });

  audioStatus.textContent = "正在合成语音…";
  try {
    prepareAudio();
    nextAudio = prefetch(sentences[0]);
    await playNext();
  } catch (error) {
    playbackFailed(error);
  }
}

const sleepExpression = /sleep|tired|困|闭眼/i;
const expressionPatterns = new Map([
  ["happy", /happy|smile|笑|开心|joy/i],
  ["angry", /angry|mad|气|怒|不高兴/i],
  ["tsundere", /tsundere|pout|傲娇|噘嘴|嘟嘴/i],
  ["sleepy", sleepExpression],
  ["shy", /shy|blush|害羞|脸红/i],
  ["sad", /sad|cry|委屈|难过|低落/i],
  ["surprised", /surpris|shock|惊/i],
  ["thinking", /think|ponder|思考|沉思|疑惑/i],
  ["sleep", sleepExpression]
]);

async function triggerSubtleExpression(model, text, action = "") {
  if ((!text && !action) || typeof model?.expression !== "function") return;
  try {
    const pattern = expressionPatterns.get(action);
    const expressions = model.internalModel?.settings?.expressions;
    if (pattern && Array.isArray(expressions)) {
      let index = expressions.findIndex(entry =>
        pattern.test(entry?.Name ?? "") || pattern.test(entry?.name ?? ""));
      if (index < 0) {
        index = expressions.findIndex(entry =>
          pattern.test((entry?.File ?? "").split(/[\\/]/).pop()));
      }
      if (index >= 0 && await model.expression(index) !== false) return;
    }
    await model.expression();
  } catch { /* Expressions are optional. */ }
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function renderReply({ text = "", source, toolTrace = [], attachments = [], transcript = "" }) {
  lastReplyText = source === "mutter" ? "" : text;
  if (!voiceSession?.recognition) {
    voiceTranscript.hidden = !transcript;
    voiceTranscript.textContent = transcript ? "你说：" + transcript : "";
  }
  byId("reply-text").textContent = text;
  replay.hidden = !lastReplyText;
  const badge = byId("reply-source");
  badge.hidden = !source;
  badge.textContent = sourceLabels.get(source) || source || "";
  const tools = byId("reply-tools");
  tools.replaceChildren(...toolTrace.map(trace =>
    element("span", [trace.summary || trace.tool, trace.status].filter(Boolean).join(" · "))));
  tools.hidden = !tools.childElementCount;

  const images = byId("reply-attachments");
  images.replaceChildren();
  for (const attachment of attachments) {
    const path = attachment.url || (attachment.filename && "/api/agent/screenshots/" + encodeURIComponent(attachment.filename));
    if (typeof path !== "string" || !path) continue;
    const sticker = attachment.sticker || path.includes("/api/stickers/");
    if (attachment.type !== "image" && !sticker) continue;
    let url;
    try { url = new URL(path, location.href); } catch { continue; }
    if (url.protocol !== "http:" && url.protocol !== "https:") continue;
    const link = document.createElement("a");
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const image = document.createElement("img");
    image.src = url.href;
    image.alt = sticker ? "表情贴纸" : "查看完整截图";
    if (sticker) {
      link.classList.add("att-sticker");
      image.classList.add("att-sticker");
    }
    link.append(image);
    images.append(link);
  }
  images.hidden = !images.childElementCount;
}

function appendHistoryMessage(msg) {
  if (!msg || renderedIds.has(msg.id)) return false;
  const follow = historyList.scrollHeight - historyList.scrollTop - historyList.clientHeight < 48;
  const user = msg.role === "user";
  const item = document.createElement("div");
  item.className = "msg-item " + (user ? "user" : "assistant");
  item.dataset.id = msg.id;
  const meta = element("div", [user ? "你" : byId("name").textContent,
    sourceLabels.get(msg.source) || msg.source, msg.created_at].filter(Boolean).join(" · "));
  meta.className = "msg-meta";
  item.append(meta, element("div", msg.content));
  let next = historyList.lastElementChild;
  while (next && Number(next.dataset.id) > msg.id) next = next.previousElementSibling;
  historyList.insertBefore(item, next ? next.nextElementSibling : historyList.firstElementChild);
  renderedIds.add(msg.id);
  lastMessageId = Math.max(lastMessageId, msg.id);
  if (follow) historyList.scrollTop = historyList.scrollHeight;
  return true;
}

async function refreshPending() {
  const data = await apiJson("/api/agent/actions?status=pending&limit=10");
  renderPendingActions(data.actions);
}

function setSleeping(value) {
  isSleeping = value;
  document.querySelector(".cottage")?.classList.toggle("is-sleeping", Boolean(value));
  sleepToggle.setAttribute("aria-pressed", String(value));
  sleepToggle.textContent = value ? "睡眠中" : "睡眠";
}

let mutterInFlight = false;
function canShowMutter() {
  return isSleeping && !voiceSession && !ttsAbortController && player.paused;
}

async function pollSleepMutter() {
  if (mutterInFlight || !canShowMutter()) return;
  mutterInFlight = true;
  try {
    const data = await apiJson("/api/sleep/mutter");
    const text = data.text?.trim();
    if (!text || !canShowMutter()) return;
    renderReply({ text: "zzZ " + text, source: "mutter" });
    void triggerSubtleExpression(currentModel, text, "sleep");
  } catch { /* Sleep mutters are optional. */ }
  finally { mutterInFlight = false; }
}

const bondDialog = byId("bond-modal");
const bondPill = byId("bond-pill");
const bondNav = byId("bond-letter-nav");
const bondReader = byId("bond-letter-reader");
const bondGenerate = byId("bond-generate-btn");
const bondClose = byId("bond-modal-close");
const bondBackdrop = byId("bond-backdrop");
const bondStatus = byId("bond-modal-status");
const bondNotice = byId("bond-notice");
const cottageNotice = byId("cottage-live-notice");
const cottageDiscoveries = byId("cottage-discoveries");
const cottageExplore = byId("cottage-explore-btn");
const cottageExploreStatus = byId("cottage-explore-status");
const bondReads = new Set();
let bondReadQueue = Promise.resolve();
let cottageLetters = [];
let cottageBondSummary;
let cottageCyber;
let cottageBondRevision = 0;
let cottageBondRequest = 0;
let activeBondLetterId;
let bondNoticeTimer;

function renderCottageBondSummary(summary, cyber = cottageCyber) {
  cottageBondSummary = summary;
  cottageCyber = cyber;
  const count = (summary?.unread_letters || 0) + (cyber?.unshared_discoveries_count || 0);
  const days = (cyber?.room_name || "海边小屋") + " · 第 " + (summary?.companion_days ?? 1) + " 天";
  const subtitle = [days, summary?.bond_title].filter(Boolean).join(" · ");
  const badge = byId("bond-unread-badge");
  byId("bond-days-text").textContent = days;
  byId("bond-modal-subtitle").textContent = subtitle;
  badge.textContent = count;
  badge.hidden = count === 0;
  bondPill.classList.toggle("has-unread", count > 0);
  bondPill.title = subtitle + " · 看看她的新发现和心事小信";
  bondPill.setAttribute("aria-label", [subtitle, "看看她的新发现和心事小信", count && count + " 条新动态"]
    .filter(Boolean).join("，"));
}

function clearBondNotice() {
  clearTimeout(bondNoticeTimer);
  bondNotice.textContent = "";
  cottageNotice.textContent = "";
}

function showCottageNotice(message) {
  clearBondNotice();
  (bondDialog.hidden ? bondNotice : cottageNotice).textContent = message;
  bondNoticeTimer = setTimeout(clearBondNotice, 4500);
}

function showCottageDiscoveryPlaceholder(message) {
  const placeholder = element("p", message);
  placeholder.className = "cottage-discovery-empty";
  cottageDiscoveries.tabIndex = -1;
  cottageDiscoveries.replaceChildren(placeholder);
}

function renderCottageDiscoveries(discoveries) {
  if (!discoveries.length) {
    showCottageDiscoveryPlaceholder("她还没有带回新的发现。");
    return;
  }
  cottageDiscoveries.tabIndex = 0;
  cottageDiscoveries.replaceChildren(...discoveries.map(discovery => {
    const card = element("article", "");
    card.className = "cottage-discovery";
    card.append(element("h4", discovery.title), element("p", discovery.summary));
    if (discovery.thought) {
      const thought = element("p", discovery.thought);
      thought.className = "cottage-discovery-thought";
      card.append(thought);
    }
    let source;
    try { source = new URL(discovery.source_url); } catch { /* The source is optional. */ }
    if (source?.protocol === "https:" || source?.protocol === "http:") {
      const link = element("a", "看看原文");
      link.href = source.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      card.append(link);
    }
    return card;
  }));
}

function showCottageLetter(letter) {
  activeBondLetterId = letter?.id;
  bondReader.hidden = !letter;
  if (!bondGenerate.disabled) bondStatus.textContent = letter ? "" : "信箱里还没有小信。";
  if (!letter) return;
  for (const chip of bondNav.children) {
    chip.setAttribute("aria-current", String(chip.dataset.letterId === String(letter.id)));
  }
  byId("bond-letter-title").textContent = letter.title;
  const date = byId("bond-letter-date");
  date.textContent = letter.created_at?.slice(0, 16).replace("T", " ") || "";
  date.dateTime = date.textContent.replace(" ", "T");
  const mood = byId("bond-letter-mood");
  mood.textContent = letter.mood || "";
  mood.hidden = !letter.mood;
  byId("bond-letter-content").textContent = letter.content;
  if (!letter.is_read && !bondReads.has(letter.id)) {
    bondReads.add(letter.id);
    bondReadQueue = bondReadQueue.then(() => markCottageLetterRead(letter));
  }
}

function renderCottageLetters(preferredId = activeBondLetterId) {
  const focusedId = bondNav.contains(document.activeElement) ? document.activeElement.dataset.letterId : undefined;
  bondNav.replaceChildren(...cottageLetters.map(letter => {
    const chip = element("button", letter.title);
    chip.type = "button";
    chip.dataset.letterId = String(letter.id);
    chip.addEventListener("click", () => showCottageLetter(letter));
    return chip;
  }));
  bondNav.hidden = cottageLetters.length < 2;
  showCottageLetter(cottageLetters.find(letter => letter.id === preferredId)
    ?? cottageLetters.find(letter => !letter.is_read) ?? cottageLetters[0]);
  if (focusedId) {
    const chip = Array.from(bondNav.children).find(button => button.dataset.letterId === focusedId);
    (chip && !bondNav.hidden ? chip : bondClose).focus();
  }
}

async function loadCottageBond() {
  const request = ++cottageBondRequest;
  const revision = cottageBondRevision;
  const [cyber, bond] = await Promise.all([
    apiJson("/api/cyber/state").catch(error => ({ error })),
    apiJson("/api/bond").catch(error => ({ error })),
  ]);
  if (request !== cottageBondRequest) return;
  if (revision !== cottageBondRevision) {
    if (!bondDialog.hidden) return loadCottageBond();
    return refreshStatus().catch(() => undefined);
  }
  ++cottageBondRevision;
  renderCottageBondSummary(bond.summary ?? cottageBondSummary, cyber.error ? cottageCyber : {
    room_name: cyber.habitat?.room_name,
    unshared_discoveries_count: cyber.unshared_discoveries_count,
  });
  if (bondDialog.hidden) return;
  if (cyber.error) {
    showCottageDiscoveryPlaceholder("暂时没能翻开她的发现：" + cyber.error.message);
  } else {
    renderCottageDiscoveries(cyber.discoveries ?? []);
  }
  if (!bond.error) {
    cottageLetters = bond.letters ?? [];
    renderCottageLetters();
  } else if (!bondGenerate.disabled) {
    bondStatus.textContent = "暂时没能打开信箱：" + bond.error.message;
  }
}

async function markCottageLetterRead(letter) {
  try {
    const data = await apiJson("/api/bond/letters/" + encodeURIComponent(letter.id) + "/read", { method: "POST" });
    letter.is_read = true;
    const currentLetter = cottageLetters.find(item => item.id === letter.id);
    if (currentLetter) currentLetter.is_read = true;
    ++cottageBondRevision;
    renderCottageBondSummary({ ...cottageBondSummary, unread_letters: data.unread_letters });
  } catch (error) {
    if (!bondDialog.hidden && activeBondLetterId === letter.id && !bondGenerate.disabled) {
      bondStatus.textContent = "未能标记已读：" + error.message;
    }
  } finally {
    bondReads.delete(letter.id);
  }
}

bondPill.addEventListener("click", () => {
  if (!bondDialog.hidden) return;
  clearBondNotice();
  activeBondLetterId = undefined;
  cottageLetters = [];
  bondNav.hidden = true;
  bondReader.hidden = true;
  showCottageDiscoveryPlaceholder("正在翻开她的发现…");
  cottageExploreStatus.textContent = cottageExplore.disabled ? "她正在网海里闲逛…" : "";
  bondStatus.textContent = bondGenerate.disabled ? "她正在写小信…" : "正在打开信箱…";
  bondDialog.hidden = false;
  if (typeof bondDialog.showModal === "function") {
    bondDialog.showModal();
  } else {
    bondBackdrop.hidden = false;
    document.querySelector(".cottage").inert = true;
    bondClose.focus();
  }
  void loadCottageBond();
});

function closeCottageBond() {
  if (bondDialog.open) bondDialog.close();
  if (!bondBackdrop.hidden) {
    bondBackdrop.hidden = true;
    document.querySelector(".cottage").inert = false;
  }
  bondDialog.hidden = true;
  clearBondNotice();
  bondPill.focus();
}

bondClose.addEventListener("click", closeCottageBond);
bondBackdrop.addEventListener("click", closeCottageBond);
bondDialog.addEventListener("cancel", event => {
  event.preventDefault();
  closeCottageBond();
});
bondDialog.addEventListener("keydown", event => {
  if (event.key === "Escape" && !bondBackdrop.hidden) closeCottageBond();
});
bondDialog.addEventListener("click", event => {
  if (event.target !== bondDialog) return;
  const { left, right, top, bottom } = bondDialog.getBoundingClientRect();
  if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) {
    closeCottageBond();
  }
});

cottageExplore.addEventListener("click", async () => {
  if (cottageExplore.disabled) return;
  cottageExplore.disabled = true;
  cottageExploreStatus.textContent = "她正在网海里闲逛…";
  try {
    const data = await apiJson("/api/cyber/explore", { method: "POST" });
    if (data.ok) {
      await loadCottageBond();
      cottageExploreStatus.textContent = "她带回了一个新发现。";
    } else {
      cottageExploreStatus.textContent = "她逛了一圈，这回还没找到想带回来的东西。";
    }
  } catch (error) {
    cottageExploreStatus.textContent = "她暂时没能出门：" + error.message;
  } finally {
    cottageExplore.disabled = false;
  }
});

bondGenerate.addEventListener("click", async () => {
  if (bondGenerate.disabled) return;
  bondGenerate.disabled = true;
  bondGenerate.textContent = "她正在写小信…";
  bondStatus.textContent = "她正在写小信…";
  try {
    const data = await apiJson("/api/bond/letters/generate", { method: "POST" });
    ++cottageBondRevision;
    renderCottageBondSummary({ ...cottageBondSummary, unread_letters: data.unread_letters });
    if (!bondDialog.hidden) {
      const letter = data.letter;
      cottageLetters = [letter, ...cottageLetters.filter(item => item.id !== letter.id)];
      renderCottageLetters(letter.id);
      bondStatus.textContent = "今天的小信写好啦。";
    }
  } catch (error) {
    if (!bondDialog.hidden) bondStatus.textContent = "小信没能写好：" + error.message;
  } finally {
    bondGenerate.disabled = false;
    bondGenerate.textContent = "写一封今天的小信";
  }
});

async function refreshStatus() {
  const bondRevision = cottageBondRevision;
  const data = await apiJson("/api/status");
  const cyber = data.cyber ?? {};
  if (bondRevision === cottageBondRevision) renderCottageBondSummary(data.bond_summary, cyber);
  byId("name").textContent = data.active_persona?.name || "Yui";
  const state = data.life?.state;
  byId("persona-status").textContent = [cyber.inner_feeling || state?.mood, cyber.sensation_line || state?.activity]
    .filter(Boolean).join(" · ");
  setSleeping(Boolean(data.screen_watch?.sleep_mode));
  return cottageBondSummary;
}

// Serialize history reads with requests that also write chat messages.
let historyQueue = Promise.resolve();
function withHistory(task) {
  historyQueue = historyQueue.then(task).catch(reportError);
  return historyQueue;
}

// A local response can jump over messages from other clients. Resume polling
// from the last fetched page so those messages still reach the drawer.
let catchUpFrom = null;
let historyReady = false;
function appendLocalMessage(msg) {
  if (msg && msg.id > lastMessageId + 1 && catchUpFrom === null) catchUpFrom = lastMessageId;
  appendHistoryMessage(msg);
}

async function readHistory() {
  let cursor = catchUpFrom ?? lastMessageId;
  let latest;
  while (true) {
    const query = cursor || catchUpFrom !== null ? "after_id=" + cursor + "&limit=30" : "limit=30";
    const { messages } = await apiJson("/chat/history?" + query);
    for (const msg of messages) {
      if (appendHistoryMessage(msg) && msg.role === "assistant") latest = msg;
      cursor = msg.id;
    }
    if (messages.length < 30 || (!historyReady && catchUpFrom === null)) break;
    catchUpFrom = cursor;
  }
  catchUpFrom = null;
  return latest;
}

function showMessage(msg) {
  renderReply({ text: msg.content, source: msg.source, toolTrace: msg.meta?.tool_trace,
    attachments: msg.meta?.attachments });
}

async function pollUpdates() {
  if (pollInFlight) return;
  pollInFlight = true;
  pendingSyncMessageId = 0;
  try {
    await withHistory(async () => {
      const previousCursor = lastMessageId;
      const latest = await readHistory();
      const speakNew = historyReady;
      historyReady = true;
      if (latest && latest.id > previousCursor) {
        showMessage(latest);
        void triggerSubtleExpression(currentModel, latest.content, latest.meta?.action || "");
        if (speakNew && autoTTS) void speakText(latest.content);
      }
      await Promise.all([refreshPending(), refreshStatus()]);
    });
  } finally {
    pollInFlight = false;
    if (pendingSyncMessageId > lastMessageId) void pollUpdates();
  }
}

function connectChatEvents() {
  if (typeof EventSource !== "function") return;
  let stream;
  try { stream = new EventSource("/api/sync/events"); } catch { return; }

  // EventSource reconnects interrupted streams and stops on HTTP 401 or 403.
  let connected = false;
  stream.onopen = () => {
    if (connected) {
      void pollUpdates();
      if (!bondDialog.hidden) void loadCottageBond();
    }
    connected = true;
  };
  stream.addEventListener("bond_letter", async event => {
    if (!bondDialog.hidden) {
      if (!bondGenerate.disabled) void loadCottageBond();
      return;
    }
    let letter;
    try {
      const data = JSON.parse(event.data);
      letter = (data?.payload ?? data)?.letter;
    } catch { /* Refresh the badge even without a letter payload. */ }
    const summary = await refreshStatus().catch(() => undefined);
    if (!bondDialog.hidden || !summary?.unread_letters) return;
    if (letter?.persona_id && letter.persona_id !== summary.persona_id) return;
    showCottageNotice("有一封心事小信到了。");
  });
  async function onCyberEvent(event) {
    let item;
    try {
      const data = JSON.parse(event.data);
      const payload = data?.payload ?? data;
      item = payload?.discovery ?? payload?.entry;
    } catch { /* Refresh the cottage even without an event payload. */ }
    const summary = await refreshStatus().catch(() => cottageBondSummary);
    if (item?.persona_id && summary?.persona_id && item.persona_id !== summary.persona_id) return;
    if (event.type === "cyber_discovery") {
      if (bondDialog.hidden || !cottageExplore.disabled) showCottageNotice("她在网海发现了一个小东西…");
      if (!bondDialog.hidden) void loadCottageBond();
    } else {
      showCottageNotice("她把今天的一点心情写进了日记。");
    }
  }
  stream.addEventListener("cyber_discovery", onCyberEvent);
  stream.addEventListener("cyber_reflection", onCyberEvent);
  stream.addEventListener("chat_message", event => {
    let data;
    try { data = JSON.parse(event.data); } catch { return; }
    const payload = data?.payload ?? data;
    const message = payload?.message ?? payload;
    if ((payload?.role ?? message?.role) !== "assistant") return;
    const id = Number(message?.id ?? message?.message_id ?? payload?.message_id);
    if (!Number.isSafeInteger(id) || id <= lastMessageId) return;
    pendingSyncMessageId = Math.max(pendingSyncMessageId, id);
    void pollUpdates();
  });
}

function renderPendingActions(actions) {
  pending.replaceChildren();
  pending.hidden = !actions.length;
  for (const entry of actions) {
    const card = document.createElement("div");
    card.dataset.id = String(entry.id);
    const row = document.createElement("div");
    row.className = "btn-row";
    for (const decision of ["approve", "reject"]) {
      const button = element("button", decision === "approve" ? "批准执行" : "取消");
      button.type = "button";
      if (decision === "reject") button.className = "reject";
      button.addEventListener("click", async () => {
        for (const control of row.children) control.disabled = true;
        await withHistory(async () => {
          // A poll ahead of this click may have rebuilt the cards.
          const activeCard = Array.from(pending.children).find(node => node.dataset.id === String(entry.id));
          if (!activeCard) return;
          const controls = activeCard.querySelectorAll("button");
          controls.forEach(control => { control.disabled = true; });
          let data;
          try {
            data = await apiJson("/api/agent/actions/" + encodeURIComponent(entry.id) + "/" + decision, { method: "POST" });
          } finally {
            controls.forEach(control => { control.disabled = false; });
          }
          const result = data.action || entry;
          renderReply({ text: data.reply, source: "webui", attachments: data.attachments,
            toolTrace: [{ summary: result.summary || result.tool_name, status: result.status }] });
          if (autoTTS && data.reply) void speakText(data.reply, { userInitiated: true });
          activeCard.remove();
          pending.hidden = !pending.childElementCount;
          await Promise.all([readHistory(), refreshPending()]);
        });
        for (const control of row.children) control.disabled = false;
      });
      row.append(button);
    }
    card.append(element("div", entry.summary || entry.tool_name), row);
    pending.append(card);
  }
}

function updateMode() {
  modeToggle.setAttribute("aria-pressed", String(auditionMode));
  action.textContent = auditionMode ? "试听" : "发送";
  phrase.placeholder = auditionMode ? "输入要试听的台词…" : "和 Yui 聊聊…（Enter 发送，Shift+Enter 换行）";
  updateMic();
}

function updateMic() {
  const recording = voiceSession?.recorder?.state === "recording"
    || Boolean(voiceSession?.recognition && !voiceSession.stopRequested);
  mic.disabled = auditionMode || (speak.disabled && !recording);
  mic.setAttribute("aria-pressed", String(recording));
  mic.title = auditionMode ? "纯试听模式不可使用麦克风" : "按一下开始说话，再按停止发送";
  const seconds = recording ? Math.min(60, Math.floor((performance.now() - voiceSession.startedAt) / 1000)) : 0;
  const clock = String(Math.floor(seconds / 60)).padStart(2, "0") + ":" + String(seconds % 60).padStart(2, "0");
  byId("mic-label").textContent = recording ? "⏹ " + clock : "🎙";
}

function stopVoiceCapture(session) {
  clearTimeout(session.limit);
  clearInterval(session.clock);
  try {
    if (session.recorder && session.recorder.state !== "inactive") session.recorder.stop();
  } finally {
    session.stream?.getTracks().forEach(track => track.stop());
  }
}

function finishVoiceSession(session) {
  if (voiceSession !== session) return;
  voiceSession = null;
  stopVoiceCapture(session);
  session.recognition?.abort();
  speak.disabled = modeToggle.disabled = false;
  updateMic();
}

function reportVoiceError(message) {
  playMicCue("error");
  audioStatus.textContent = message;
}

function startBrowserRecognition(session) {
  const noSpeech = "未识别到清晰人声，请重试。";
  const serviceUnavailable = "浏览器在线语音服务不可用，可在控制台切到本机离线模式或云端 Key。";
  const errors = {
    "not-allowed": "麦克风权限被拒绝，请在浏览器中允许麦克风访问后重试。",
    "audio-capture": "无法读取麦克风，请检查设备是否已连接或被占用。",
    "network": serviceUnavailable,
    "service-not-allowed": serviceUnavailable
  };
  function fail(message) {
    if (voiceSession !== session) return;
    finishVoiceSession(session);
    voiceTranscript.hidden = true;
    voiceTranscript.textContent = "";
    reportVoiceError(message);
  }

  try {
    const recognition = new SpeechRecognition();
    recognition.lang = sttLanguage;
    recognition.interimResults = true;
    recognition.continuous = false;
    recognition.maxAlternatives = 1;
    session.finalText = session.interimText = "";
    recognition.onresult = event => {
      if (voiceSession !== session) return;
      session.finalText = session.interimText = "";
      for (let index = 0; index < event.results.length; index += 1) {
        const result = event.results[index];
        if (result.isFinal) session.finalText += result[0].transcript;
        else session.interimText += result[0].transcript;
      }
      voiceTranscript.textContent = "正在听：" + ((session.finalText + session.interimText).trim() || "…");
    };
    recognition.onerror = event => {
      if (event.error === "no-speech" && session.stopText) return;
      fail(event.error === "no-speech" ? noSpeech : errors[event.error] || "浏览器语音识别失败，请重试。");
    };
    recognition.onend = () => {
      if (voiceSession !== session) return;
      session.recognition = null;
      const finalText = session.stopRequested
        ? (session.finalText + session.interimText).trim() || session.stopText
        : session.finalText.trim();
      if (!finalText) {
        fail(noSpeech);
        return;
      }
      playMicCue("stop");
      finishVoiceSession(session);
      voiceTranscript.textContent = "你说：" + finalText;
      audioStatus.textContent = "⏳ 等待 Yui 回复…";
      void sendChatMessage(finalText, { source: "live2d_voice", transcript: finalText, inputIsVoice: true });
    };
    playMicCue("start");
    recognition.start();
    session.recognition = recognition;
    session.startedAt = performance.now();
    session.clock = setInterval(updateMic, 250);
    session.limit = setTimeout(() => requestVoiceStop(session), 60_000);
    updateMic();
    voiceTranscript.textContent = "正在听：…";
    voiceTranscript.hidden = false;
    audioStatus.textContent = "🎙 浏览器实时语音聆听中…说完自动发送或再按停止";
  } catch (error) {
    fail(error.name === "NotAllowedError" ? errors["not-allowed"] : "无法启动浏览器语音识别，请重试。");
  }
}

async function submitRecording(session) {
  stopVoiceCapture(session);
  if (voiceSession !== session) return;
  playMicCue("stop");
  audioStatus.textContent = "⏳ 正在识别并等待 Yui 回复…";
  updateMic();
  const type = session.chunks[0]?.type || session.recorder.mimeType || "audio/webm";
  const subtype = type.split(";")[0].split("/")[1]?.toLowerCase();
  const extensions = { mp4: "m4a", "x-m4a": "m4a", "x-wav": "wav", mpeg: "mp3" };
  const filename = "voice." + (extensions[subtype] || subtype || "webm");
  const blob = new Blob(session.chunks, { type });
  if (!blob.size) {
    finishVoiceSession(session);
    reportVoiceError("未检测到清晰人声，请重试。");
    return;
  }
  const body = new FormData();
  body.append("file", blob, filename);
  body.append("source", "live2d_voice");
  body.append("language", "");
  body.append("include_tts", "false");
  await withHistory(async () => {
    if (voiceSession !== session) return;
    let data;
    try {
      data = await apiJson("/api/voice/chat", { method: "POST", body });
    } catch (error) {
      if (voiceSession === session) reportVoiceError("语音聊天失败 · " + error.message);
      return;
    } finally {
      finishVoiceSession(session);
    }
    if (data.empty || data.transcript?.trim() === "") {
      reportVoiceError("未检测到清晰人声，请重试。");
      return;
    }
    appendLocalMessage(data.user_message);
    appendLocalMessage(data.assistant_message);
    renderReply({ text: data.reply, source: "live2d_voice", transcript: data.transcript,
      toolTrace: data.tool_trace, attachments: data.attachments });
    renderPendingActions(data.pending_actions ?? []);
    void triggerSubtleExpression(currentModel, data.reply, data.action || "");
    if (autoTTS) void speakText(data.reply, { userInitiated: true });
    else audioStatus.textContent = "已识别语音，Yui 已回复。";
  });
}

function requestVoiceStop(session) {
  if (voiceSession !== session) return;
  if (session.recognition) {
    session.stopRequested = true;
    session.stopText = (session.finalText + session.interimText).trim();
    session.recognition.stop();
  }
  stopVoiceCapture(session);
  updateMic();
}

mic.addEventListener("click", async () => {
  if (auditionMode || mic.disabled) return;
  const configReady = syncVoiceConfig();
  if (voiceSession) {
    requestVoiceStop(voiceSession);
    return;
  }
  if (!window.isSecureContext) {
    reportVoiceError("麦克风需要 HTTPS 或本机地址，请从安全页面打开海边小屋。");
    return;
  }
  const session = { chunks: [] };
  voiceSession = session;
  speak.disabled = modeToggle.disabled = true;
  updateMic();
  stopSpeech();
  try { prepareAudio(); } catch { /* Recording can proceed without Web Audio. */ }
  await configReady;
  if (voiceSession !== session) return;
  if (useBrowserStt && SpeechRecognition) {
    startBrowserRecognition(session);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    finishVoiceSession(session);
    reportVoiceError("当前浏览器不支持麦克风录音。");
    return;
  }
  audioStatus.textContent = "正在请求麦克风权限…";
  try {
    session.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (voiceSession !== session) {
      stopVoiceCapture(session);
      return;
    }
    const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"]
      .find(type => window.MediaRecorder.isTypeSupported?.(type));
    const recorder = new window.MediaRecorder(session.stream, mimeType ? { mimeType } : undefined);
    session.recorder = recorder;
    recorder.addEventListener("dataavailable", event => {
      if (event.data.size) session.chunks.push(event.data);
    });
    recorder.addEventListener("stop", () => void submitRecording(session));
    recorder.addEventListener("error", event => {
      if (voiceSession !== session) return;
      finishVoiceSession(session);
      reportVoiceError("麦克风录音失败 · " + (event.error?.message || "请重试"));
    });
    recorder.start();
    playMicCue("start");
    session.startedAt = performance.now();
    session.clock = setInterval(updateMic, 250);
    session.limit = setTimeout(() => requestVoiceStop(session), 60_000);
    updateMic();
    audioStatus.textContent = "🎙 正在聆听，请说话…（再按停止）";
  } catch (error) {
    if (voiceSession !== session) return;
    finishVoiceSession(session);
    const messages = { NotAllowedError: "麦克风权限被拒绝，请在浏览器中允许麦克风访问后重试。",
      NotFoundError: "未找到可用的麦克风。", NotReadableError: "无法读取麦克风，请检查设备是否被占用。" };
    reportVoiceError(messages[error.name] || "无法开始录音 · " + error.message);
  }
});

window.addEventListener("pagehide", () => {
  if (voiceSession?.recognition) {
    voiceTranscript.hidden = true;
    voiceTranscript.textContent = "";
  }
  if (voiceSession) finishVoiceSession(voiceSession);
});

async function sendChatMessage(text, { source = "live2d", transcript, inputIsVoice = false, onSent } = {}) {
  speak.disabled = modeToggle.disabled = true;
  updateMic();
  action.textContent = "思考中…";
  await withHistory(async () => {
    const data = await apiJson("/chat", postJson({ message: text, source, input_is_voice: inputIsVoice }));
    onSent?.();
    appendLocalMessage(data.user_message);
    appendLocalMessage(data.assistant_message);
    renderReply({ text: data.reply, source, transcript, toolTrace: data.tool_trace, attachments: data.attachments });
    void triggerSubtleExpression(currentModel, data.reply, data.action || "");
    if (autoTTS && (data.voice?.should_speak ?? inputIsVoice)) {
      void speakText(data.voice?.spoken_text || data.reply, { userInitiated: true });
    } else if (transcript) {
      audioStatus.textContent = "已识别语音，Yui 已回复。";
    }
    await refreshPending();
  });
  speak.disabled = modeToggle.disabled = false;
  updateMode();
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  const original = phrase.value;
  const text = original.trim();
  if (!text || speak.disabled) return;
  if (auditionMode) {
    void speakText(text, { userInitiated: true });
    return;
  }
  await sendChatMessage(text, { onSent: () => {
    if (phrase.value === original) phrase.value = "";
  } });
});

phrase.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!speak.disabled) form.requestSubmit();
  }
});
replay.addEventListener("click", () => speakText(lastReplyText, { userInitiated: true }));
autoToggle.setAttribute("aria-pressed", String(autoTTS));
autoToggle.addEventListener("click", () => {
  autoTTS = !autoTTS;
  try { localStorage.setItem(autoKey, String(autoTTS)); } catch { /* Storage is optional. */ }
  autoToggle.setAttribute("aria-pressed", String(autoTTS));
});
modeToggle.addEventListener("click", () => {
  auditionMode = !auditionMode;
  updateMode();
});
updateMode();
void syncVoiceConfig();

function setDrawer(open) {
  drawer.hidden = !open;
  historyToggle.setAttribute("aria-expanded", String(open));
  if (open) historyList.scrollTop = historyList.scrollHeight;
  (open ? byId("history-close") : historyToggle).focus();
}
historyToggle.addEventListener("click", () => setDrawer(drawer.hidden));
byId("history-close").addEventListener("click", () => setDrawer(false));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !importModal.open && !bondDialog.open && !drawer.hidden) setDrawer(false);
});

sleepToggle.addEventListener("click", async () => {
  sleepToggle.disabled = true;
  await withHistory(async () => {
    const data = await apiJson("/api/probe/sleep", postJson({ sleep: !isSleeping }));
    setSleeping(data.sleep_mode);
  });
  sleepToggle.disabled = false;
});

watch.addEventListener("click", async () => {
  watch.disabled = true;
  audioStatus.textContent = "正在看屏…";
  await withHistory(async () => {
    const data = await apiJson("/api/screen_watch/trigger", { method: "POST" });
    if (!data.ok || !data.text) {
      const reasons = { self_immune: "当前窗口受保护或在忽略列表中", in_flight: "已有点评正在生成",
        no_api_key: "尚未配置 LLM API Key", empty: "模型未返回点评", watchdog: "点评超时", error: "点评生成失败" };
      audioStatus.textContent = "未生成点评 · " + (reasons[data.reason] || data.reason || "暂无内容");
      return;
    }
    const msg = { id: data.message_id, role: "assistant", source: "screen_watch",
      created_at: data.timestamp, content: data.text, meta: data };
    appendLocalMessage(msg);
    showMessage(msg);
    audioStatus.textContent = "已收到看屏点评。";
    if (autoTTS) void speakText(data.text, { userInitiated: true });
  });
  watch.disabled = false;
});

withHistory(async () => {
  await Promise.all([
    refreshStatus().catch(reportError),
    refreshPending().catch(reportError),
    readHistory().then(latest => {
      if (latest) showMessage(latest);
      historyReady = true;
    }).catch(reportError)
  ]);
});
setInterval(pollUpdates, 3000);
connectChatEvents();
setInterval(pollSleepMutter, 55000);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) void pollUpdates();
});
