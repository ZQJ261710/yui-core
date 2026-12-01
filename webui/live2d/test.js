const modelStatus = document.querySelector("#model-status");
const audioStatus = document.querySelector("#audio-status");
const player = document.querySelector("#player");
let context, analyser, samples, request, audioUrl;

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
    script.onerror = () => reject(new Error("运行库缺失：" + name));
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
  if (!picker.length) throw new Error("尚未导入模型");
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
  document.querySelector("#import-help").hidden = false;
});

document.querySelector("#speech-form").addEventListener("submit", async event => {
  event.preventDefault();
  const text = document.querySelector("#phrase").value.trim();
  if (!text) return;
  request?.abort();
  const current = new AbortController();
  request = current;
  player.pause();
  player.hidden = true;
  player.removeAttribute("src");
  player.load();
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = null;
  const action = document.querySelector("#action");
  action.textContent = "合成中";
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
    await context.resume();
    const response = await fetch("/api/tts/preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }), signal: current.signal
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || "语音服务暂时不可用");
    }
    const blob = await response.blob();
    if (current.signal.aborted) return;
    audioUrl = URL.createObjectURL(blob);
    player.src = audioUrl;
    player.hidden = false;
    await player.play();
    if (!current.signal.aborted) audioStatus.textContent = "合成完成，可暂停或重播。";
  } catch (error) {
    if (!current.signal.aborted) {
      audioStatus.textContent = error.name === "NotAllowedError"
        ? "请使用音频控件开始播放。" : "试听失败，可重试 · " + error.message;
    }
  } finally {
    if (!current.signal.aborted) action.textContent = "试听";
  }
});
