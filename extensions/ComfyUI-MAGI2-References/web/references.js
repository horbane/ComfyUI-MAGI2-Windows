import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const selector = '[data-testid="app-mode-widget-item"][data-widget-key$=":use_references"]';
const panel = document.createElement("div");
panel.id = "magi2-ref-panel";
panel.innerHTML = `
  <style>
    #magi2-ref-panel { padding: 4px 12px 8px; font-size: 13px; line-height: 1.4 }
    #magi2-ref-panel p { margin: 0 0 9px; opacity: .85 }
    #magi2-ref-panel .mr-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 8px }
    #magi2-ref-panel button { background: none; font: inherit; color: inherit; cursor: pointer }
    #magi2-ref-panel button:disabled { cursor: wait; opacity: .65 }
    #magi2-ref-panel .mr-tile { position: relative; min-width: 0 }
    #magi2-ref-panel .mr-pick {
      box-sizing: border-box; border-radius: 8px; height: 104px; width: 100%; overflow: hidden;
      border: 1px solid color-mix(in srgb,currentColor 22%,transparent); display: flex;
      flex-direction: column; align-items: center; justify-content: center; gap: 5px;
      background: color-mix(in srgb,currentColor 4%,transparent);
    }
    #magi2-ref-panel .mr-pick:hover, #magi2-ref-panel .mr-pick:focus-visible,
    #magi2-ref-panel .mr-over { outline: 2px solid var(--color-primary,#579ce8); outline-offset: -2px }
    #magi2-ref-panel .mr-pick img { width: 100%; height: 71px; object-fit: contain }
    #magi2-ref-panel .mr-empty { border-style: dashed; grid-column: 1 / -1; height: 73px }
    #magi2-ref-panel .mr-remove {
      position: absolute; right: 4px; top: 4px; background: #121315e6;
      color: white; font-size: 18px; line-height: 22px; width: 23px; border-radius: 50%;
    }
    #magi2-ref-panel .mr-note { margin-top: 7px; font-size: 12px; opacity: .78 }
    #magi2-ref-panel [role=alert] { color: #ed8054; overflow-wrap: anywhere }
  </style>
  <p>Use <b>ref_1</b>, <b>ref_2</b> and so on in the prompt. Example: ref_1 walks into the room in ref_2.</p>
  <div class="mr-grid"></div>
  <div role="status" class="mr-note"></div>
  <div role="alert"></div>`;

const grid = panel.querySelector(".mr-grid");
const note = panel.querySelector("[role=status]");
const alert = panel.querySelector("[role=alert]");
let active, busy = false, previous, frame;
const slots = node => [1,2,3,4].map(i => node.widgets.find(w => w.name === "ref_" + i));
const names = node => slots(node).map(w => w.value || "").filter(Boolean);

function setFiles(node, files) {
  if (node !== active || node.graph !== app.graph) return;
  const graph = node.graph;
  graph.beforeChange?.();
  for (const [i, w] of slots(node).entries()) {
    const old = w.value;
    const value = files[i] ?? "";
    if (old === value) continue;
    w.value = value;
    w.callback?.(value);
    node.onWidgetChanged?.(w.name, value, old, w);
  }
  graph.afterChange?.();
  graph.setDirtyCanvas(true, true);
  schedule();
}

async function upload(node, index, files) {
  if (busy || !files.length || node !== active) return;
  const values = names(node);
  const count = index < values.length ? 1 : 4 - values.length;
  alert.textContent = "";
  if (files.length > count) {
    alert.textContent = `Choose up to ${count} image(s) here.`;
    return;
  }
  busy = true;
  render();
  try {
    const uploaded = [];
    for (const file of files) {
      if (!/\.(jpe?g|png|webp)$/i.test(file.name)) throw Error("Use PNG, JPEG or WebP images.");
      const body = new FormData();
      body.append("image", file);
      body.append("type", "input");
      body.append("subfolder", "magi2-references");
      const res = await api.fetchApi("/upload/image", { method: "POST", body });
      if (!res.ok) throw Error("Upload failed. Please retry.");
      const item = await res.json();
      if (!item.name) throw Error("ComfyUI returned no filename.");
      uploaded.push([item.subfolder, item.name].filter(Boolean).join("/"));
    }
    values.splice(index, 1, ...uploaded);
    setFiles(node, values);
  } catch (e) {
    if (active === node) alert.textContent = e.message;
  } finally {
    busy = false;
    schedule();
  }
}

function pick(node, index, multiple) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = "image/png,image/jpeg,image/webp";
  input.multiple = multiple;
  input.onchange = () => upload(node, index, Array.from(input.files));
  input.click();
}

function render() {
  const node = app.rootGraphOrUndefined?.nodes?.find(n => n.type === "Magi2AppEncode");
  const host = node && document.querySelector(selector);
  if (!host || !node.widgets?.find(w => w.name === "use_references")?.value) {
    panel.remove();
    active = previous = undefined;
    alert.textContent = "";
    return;
  }
  if (panel.parentElement !== host) host.append(panel);
  const files = names(node);
  const signature = JSON.stringify([files, busy]);
  if (active === node && signature === previous) return;
  if (active !== node) alert.textContent = "";
  active = node;
  previous = signature;
  grid.replaceChildren();
  note.textContent = busy ? "Uploading… wait before running." :
    `${files.length} / 4 images · PNG, JPEG or WebP`;
  for (let i = 0; i < Math.min(files.length + 1, 4); i++) {
    const name = files[i];
    const tile = document.createElement("div");
    tile.className = "mr-tile";
    const button = document.createElement("button");
    button.type = "button";
    button.disabled = busy;
    button.className = "mr-pick";
    button.onclick = () => pick(node, i, !name);
    for (const kind of ["dragenter","dragover","dragleave","drop"]) {
      button.addEventListener(kind, e => {
        e.preventDefault();
        e.stopPropagation();
        button.classList.toggle("mr-over", kind === "dragover" || kind === "dragenter");
        if (kind === "drop") upload(node, i, Array.from(e.dataTransfer.files));
      });
    }
    if (name) {
      const image = document.createElement("img");
      const path = name.split("/");
      const query = new URLSearchParams({type:"input", filename:path.pop(), subfolder:path.join("/")});
      image.src = api.apiURL("/view?" + query);
      image.alt = "Reference " + (i + 1);
      image.onerror = () => { image.alt = "Reselect image"; };
      button.title = "Replace " + name;
      button.append(image, "ref_" + (i + 1));
      const clear = document.createElement("button");
      clear.type = "button";
      clear.className = "mr-remove";
      clear.textContent = "×";
      clear.disabled = busy;
      clear.setAttribute("aria-label", "Remove ref_" + (i + 1));
      clear.onclick = () => {
        alert.textContent = "";
        setFiles(node, files.filter((_, j) => j !== i));
        if (i < files.length - 1) alert.textContent = "Images renumbered. Check the tags in your prompt.";
      };
      tile.append(button, clear);
      grid.append(tile);
    } else {
      button.classList.add("mr-empty");
      button.textContent = files.length ? "+ Add ref_" + (i + 1) : "+ Choose or drop images";
      grid.append(button);
    }
  }
}

function schedule() {
  if (frame) return;
  frame = requestAnimationFrame(() => { frame = undefined; render(); });
}

app.registerExtension({
  name: "MAGI2.ReferenceImages",
  afterConfigureGraph: schedule,
  setup() {
    // App controls remount on mode switches, tab changes and undo.
    new MutationObserver(changes => {
      if (changes.some(c => !panel.contains(c.target) &&
          (c.target.closest?.(selector) || Array.from(c.addedNodes).some(el =>
            el.matches?.(selector) || el.querySelector?.(selector))))) schedule();
    }).observe(document.body, {subtree: true, childList: true, attributes: true,
      attributeFilter: ["aria-checked", "aria-pressed", "data-state", "checked"]});
    document.addEventListener("change", e => { if (e.target.closest?.(selector)) schedule(); }, true);
    document.addEventListener("click", e => { if (e.target.closest?.(selector)) schedule(); }, true);
    schedule();
  }
});
