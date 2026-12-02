const modelStatus = document.querySelector("#model-status");
const audioStatus = document.querySelector("#audio-status");
const player = document.querySelector("#player");
const byId = id => document.getElementById(id);
const form = byId("speech-form");
const phrase = byId("phrase");
const speak = byId("speak");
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
  live2d: "海边小屋", webui: "控制台", discord: "Discord",
  proactive: "主动搭话", screen_watch: "主动看屏", voice_greet: "语音连线",
  reminder: "定时提醒"
}));
let context, analyser, samples, ttsAbortController, audioUrl, currentModel;
let autoTTS = true;
try { autoTTS = localStorage.getItem(autoKey) !== "false"; } catch { /* Storage is optional. */ }
let auditionMode = false;
let isSleeping = false;
let lastMessageId = 0;
let lastReplyText = "";
let pollInFlight = false;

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

async function getModelInfo(url) {
  const response = await fetch(url, { cache: "no-store" });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "无法读取模型信息");
  return data;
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

async function loadAvatar() {
  const catalog = await getModelInfo("/api/live2d/models");
  const picker = document.querySelector("#character");
  for (const info of catalog.models) picker.add(new Option(info.name, info.id));
  if (!picker.length) {
    byId("import-help").hidden = false;
    throw new Error("尚未导入模型");
  }
  for (const name of ["live2dcubismcore.min.js", "pixi.min.js", "cubism4.min.js"]) {
    await loadScript(name);
  }
  const view = document.querySelector("#avatar");
  const viewport = document.querySelector("#viewport");
  if (!PIXI.utils.isWebGLSupported()) throw new Error("WebGL 不可用，请检查浏览器图形加速。");
  const app = new PIXI.Application({
    view, backgroundAlpha: 0, antialias: true, autoDensity: true,
    resolution: Math.min(devicePixelRatio, 2)
  });
  let current;
  const portrait = document.querySelector("#portrait");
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
  const diagnostics = document.querySelector("#diagnostics");
  const storageKey = "yui.live2d.character";
  const frames = { "same-sister": [2.45, 0.46], kamiyahakuko: [1.9, 0.46], jian: [1.9, 0.46] };
  const dispose = model => model.destroy({ texture: true, baseTexture: true });
  let loading = false;
  async function selectCharacter() {
    if (loading) return;
    loading = true;
    try {
      while (true) {
        const id = picker.value;
        if (current?.id === id) {
          modelStatus.textContent = current.status;
          diagnostics.classList.toggle("ready", current.hasMouth);
          break;
        }
        diagnostics.classList.remove("ready");
        modelStatus.textContent = "正在加载角色…";
        try {
          const info = await getModelInfo("/api/live2d/model?id=" + encodeURIComponent(id));
          if (picker.value !== id) continue;
          const model = await PIXI.live2d.Live2DModel.from(info.url, { autoInteract: false });
          if (picker.value !== id) { dispose(model); continue; }
          model.anchor.set(0.5);
          const hasMouth = bindLipSync(model);
          const [zoom, offset] = frames[id];
          const previous = current;
          const status = hasMouth ? "模型已加载 · 口型可用" : "未找到嘴部开合参数，仍可试听。";
          current = { id, model, height: model.getLocalBounds().height, zoom, offset, status, hasMouth };
          currentModel = model;
          app.stage.addChild(model);
          fit();
          if (previous) dispose(previous.model);
          view.setAttribute("aria-label", info.name + " Live2D 角色");
          const credit = document.createElement(info.link ? "a" : "span");
          if (info.link) credit.href = info.link;
          credit.textContent = "Live2D 模型：" + (info.author || info.name);
          document.querySelector("#credit").replaceChildren(credit);
          modelStatus.textContent = status;
          diagnostics.classList.toggle("ready", hasMouth);
          try { localStorage.setItem(storageKey, id); } catch { /* Storage is optional. */ }
          break;
        } catch (error) {
          if (picker.value !== id) continue;
          modelStatus.textContent = "模型加载失败 · " + error.message;
          if (current) picker.value = current.id;
          break;
        }
      }
    } finally { loading = false; }
  }
  let saved;
  try { saved = localStorage.getItem(storageKey); } catch { /* Storage is optional. */ }
  picker.value = catalog.models.some(m => m.id === saved) ? saved : catalog.default;
  if (!picker.value) picker.selectedIndex = 0;
  picker.disabled = false;
  picker.addEventListener("change", selectCharacter);
  await selectCharacter();
}

loadAvatar().catch(error => {
  modelStatus.textContent = "模型加载失败 · " + error.message;
});

async function apiJson(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || response.statusText || String(response.status));
  }
  return response.json();
}

function postJson(body) {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

function reportError(error) {
  audioStatus.textContent = "请求失败 · " + error.message;
}

function resumeAudio() {
  context?.resume().catch(() => {});
}

player.addEventListener("play", resumeAudio);

async function speakText(text, { userInitiated = false } = {}) {
  text = text?.trim();
  if (!text) return;
  ttsAbortController?.abort();
  const controller = new AbortController();
  ttsAbortController = controller;
  player.pause();
  player.hidden = true;
  player.removeAttribute("src");
  player.load();
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = null;
  audioStatus.textContent = "正在合成语音…";
  try {
    if (!context) {
      context = new AudioContext();
      analyser = context.createAnalyser();
      analyser.fftSize = 1024;
      samples = new Float32Array(analyser.fftSize);
      context.createMediaElementSource(player).connect(analyser);
      analyser.connect(context.destination);
    }
    resumeAudio();
    const response = await fetch("/api/tts/preview", { ...postJson({ text }), signal: controller.signal });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || "语音服务暂时不可用");
    }
    const blob = await response.blob();
    if (controller.signal.aborted) return;
    audioUrl = URL.createObjectURL(blob);
    player.src = audioUrl;
    player.hidden = false;
    await player.play();
    if (!controller.signal.aborted) audioStatus.textContent = "合成完成，可暂停或重播。";
  } catch (error) {
    if (controller.signal.aborted) return;
    audioStatus.textContent = !userInitiated && error.name === "NotAllowedError" && !player.hidden
      ? "语音已备好，点击播放控件后即可自动朗读。" : "语音播放失败 · " + error.message;
  }
}

async function triggerSubtleExpression(model, text) {
  try {
    if (text && model?.internalModel?.motionManager?.expressionManager) await model.expression();
  } catch { /* Expressions are optional. */ }
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function renderReply({ text = "", source, toolTrace = [], attachments = [] }) {
  lastReplyText = text;
  byId("reply-text").textContent = text;
  replay.hidden = !text;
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
    if (attachment.type !== "image") continue;
    const path = attachment.url || (attachment.filename && "/api/agent/screenshots/" + encodeURIComponent(attachment.filename));
    if (!path) continue;
    let url;
    try { url = new URL(path, location.href); } catch { continue; }
    if (url.protocol !== "http:" && url.protocol !== "https:") continue;
    const link = document.createElement("a");
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const image = document.createElement("img");
    image.src = url.href;
    image.alt = "查看完整截图";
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
  sleepToggle.setAttribute("aria-pressed", String(value));
  sleepToggle.textContent = value ? "睡眠中" : "睡眠";
}

async function refreshStatus() {
  const data = await apiJson("/api/status");
  byId("name").textContent = data.active_persona?.name || "Yui";
  const state = data.life?.state;
  byId("persona-status").textContent = [state?.mood, state?.activity].filter(Boolean).join(" · ");
  setSleeping(Boolean(data.screen_watch?.sleep_mode));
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
  try {
    await withHistory(async () => {
      const latest = await readHistory();
      const speakNew = historyReady;
      historyReady = true;
      if (!latest) return;
      showMessage(latest);
      if (speakNew && autoTTS) void speakText(latest.content);
      await Promise.all([refreshPending(), refreshStatus()]);
    });
  } finally { pollInFlight = false; }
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
  speak.disabled = modeToggle.disabled = true;
  action.textContent = "思考中…";
  await withHistory(async () => {
    const data = await apiJson("/chat", postJson({ message: text, source: "live2d" }));
    if (phrase.value === original) phrase.value = "";
    appendLocalMessage(data.user_message);
    appendLocalMessage(data.assistant_message);
    renderReply({ text: data.reply, source: "live2d", toolTrace: data.tool_trace, attachments: data.attachments });
    void triggerSubtleExpression(currentModel, data.reply);
    if (autoTTS) void speakText(data.reply, { userInitiated: true });
    await refreshPending();
  });
  speak.disabled = modeToggle.disabled = false;
  updateMode();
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

function setDrawer(open) {
  drawer.hidden = !open;
  historyToggle.setAttribute("aria-expanded", String(open));
  if (open) historyList.scrollTop = historyList.scrollHeight;
  (open ? byId("history-close") : historyToggle).focus();
}
historyToggle.addEventListener("click", () => setDrawer(drawer.hidden));
byId("history-close").addEventListener("click", () => setDrawer(false));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !drawer.hidden) setDrawer(false);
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
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) void pollUpdates();
});
