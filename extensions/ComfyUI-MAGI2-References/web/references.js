import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const selector = '[data-testid="app-mode-widget-item"][data-widget-key$=":use_references"]';
const types = {
  image: { limit: 8, extensions: ["png", "jpg", "jpeg", "webp"] },
  video: { limit: 2, extensions: ["mp4", "mov", "webm", "mkv"] },
  audio: { limit: 2, extensions: ["wav", "flac", "mp3", "m4a", "ogg", "aac"] }
};
const kinds = Object.keys(types);
const max = Object.values(types).reduce((sum, t) => sum + t.limit, 0);
const kindOf = name => kinds.find(k => types[k].extensions.includes(name.split(".").pop().toLowerCase()));
const widget = (node, key) => node.widgets.find(w => w.name === key);
const panel = document.createElement("section");
panel.id = "magi2-ref-panel";
panel.setAttribute("aria-label", "Reference media");
panel.innerHTML = '<style></style><p>Use <b>ref_1</b>, <b>ref_2</b>… in the prompt. Drop files below or choose them in order.</p>' +
  '<div class="mr-grid"></div><div class="mr-toolbar">' +
  '<select aria-label="Reference file type"><option value="">All types</option><option value="image">Image</option>' +
  '<option value="video">Video</option><option value="audio">Audio</option></select>' +
  '<button type="button" class="mr-add">+ Add Reference</button></div>' +
  '<div role="status"></div><small>Video and audio clips must be 2–30 s. Try 2 s first.</small><div role="alert"></div>';
const grid = panel.querySelector(".mr-grid");
const add = panel.querySelector(".mr-add");
const filter = panel.querySelector("select");
const note = panel.querySelector("[role=status]");
const warning = panel.querySelector("[role=alert]");
let active, busy = false, previous, frame;

function entries(node) {
  const muted = new Set((widget(node, "mute_videos")?.value || "").split(",").map(Number));
  return Array.from({ length: max }, (_, i) => ({
    name: widget(node, "ref_" + (i + 1))?.value || "", mute: muted.has(i + 1)
  })).filter(item => item.name);
}

function setFiles(node, items) {
  if (node !== active || node.graph !== app.graph) return;
  const graph = node.graph;
  const values = Array.from({ length: max }, (_, i) => ["ref_" + (i + 1), items[i]?.name || ""]);
  values.push(["mute_videos", items.flatMap((item, i) => item.mute ? [i + 1] : []).join(",")]);
  graph.beforeChange?.();
  for (const [key, value] of values) {
    const w = widget(node, key);
    const old = w.value;
    if (old === value) continue;
    w.value = value;
    w.callback?.(value);
    node.onWidgetChanged?.(key, value, old, w);
  }
  graph.afterChange?.();
  graph.setDirtyCanvas(true, true);
  schedule();
}

const count = (items, kind) => items.filter(item => kindOf(item.name) === kind).length;

async function upload(node, index, files) {
  if (busy || !files.length || !node || node !== active || !widget(node, "mute_videos")) return;
  const items = entries(node);
  const before = JSON.stringify(items);
  warning.textContent = "";
  try {
    if (index < items.length && files.length !== 1) throw Error("Choose one replacement file.");
    const next = items.slice();
    next.splice(index, 1, ...files);
    if (next.length > max) throw Error("Choose up to 12 references in total.");
    if (files.some(f => !kindOf(f.name))) throw Error("Unsupported format. Try PNG, MP4 or WAV.");
    for (const kind of kinds) {
      if (count(next, kind) > types[kind].limit) throw Error("Use up to " + types[kind].limit + " " + kind + " references.");
    }
    busy = true;
    render();
    const uploaded = [];
    for (const file of files) {
      const body = new FormData();
      body.append("image", file);
      body.append("type", "input");
      body.append("subfolder", "magi2-references");
      const res = await api.fetchApi("/upload/image", { method: "POST", body });
      if (!res.ok) throw Error("Upload failed (" + res.status + "). Check the file size and retry.");
      const value = await res.json();
      if (!value.name || kindOf(value.name) !== kindOf(file.name)) throw Error("Unexpected upload response.");
      uploaded.push({ name: [value.subfolder, value.name].filter(Boolean).join("/"), mute: false });
    }
    if (before !== JSON.stringify(entries(node))) throw Error("References changed during upload. Choose the files again.");
    items.splice(index, 1, ...uploaded);
    setFiles(node, items);
  } catch (e) {
    if (active === node) warning.textContent = e.message;
  } finally {
    busy = false;
    schedule();
  }
}

function pick(node, index, multiple) {
  const input = document.createElement("input");
  input.type = "file";
  const selected = multiple && filter.value ? [filter.value] : kinds;
  input.accept = selected.flatMap(k => types[k].extensions.map(ext => "." + ext)).join(",");
  input.multiple = multiple;
  input.onchange = () => upload(node, index, Array.from(input.files));
  input.click();
}

function dropTarget(element, index) {
  for (const event of ["dragenter", "dragover", "dragleave", "drop"]) {
    element.addEventListener(event, e => {
      e.preventDefault();
      e.stopPropagation();
      element.classList.toggle("mr-over", ["dragenter", "dragover"].includes(event));
      if (event === "drop") upload(active, index(), Array.from(e.dataTransfer.files));
    });
  }
}
add.onclick = () => pick(active, entries(active).length, true);
dropTarget(add, () => entries(active).length);

function control(text, label, action) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = text;
  b.title = label;
  b.setAttribute("aria-label", label);
  b.disabled = busy;
  b.onclick = action;
  return b;
}

function tile(node, items, i) {
  const item = items[i];
  const kind = kindOf(item.name);
  const tag = "ref_" + (i + 1);
  const card = document.createElement("div");
  card.className = "mr-tile mr-" + kind;
  const path = item.name.split("/");
  const filename = path.pop();
  const query = new URLSearchParams({type: "input", filename, subfolder: path.join("/")});
  const replace = control(tag + " · " + kind, "Replace " + tag + " (" + filename + ")", () => pick(node, i, false));
  replace.className = "mr-replace";
  dropTarget(card, () => i);
  const clear = control("×", "Remove " + tag, () => {
    warning.textContent = i < items.length - 1 ? "References renumbered. Check your prompt tags." : "";
    setFiles(node, items.filter((_, j) => j !== i));
  });
  clear.className = "mr-remove";
  card.append(replace, clear);
  if (kind) {
    if (kind !== "image") {
      const caption = document.createElement("small");
      caption.className = "mr-name";
      caption.textContent = caption.title = filename;
      card.append(caption);
    }
    const media = document.createElement(kind === "image" ? "img" : kind);
    media.title = filename;
    if (kind === "image") {
      media.alt = filename;
      media.onclick = () => replace.click();
    } else {
      media.controls = true;
      media.preload = "metadata";
      media.setAttribute("aria-label", tag + " preview");
      media.onloadedmetadata = () => {
        if (Number.isFinite(media.duration) && (media.duration < 1.9 || media.duration > 30.1)) {
          const error = document.createElement("small");
          error.className = "mr-warning";
          error.textContent = "Choose a 2–30 s clip.";
          card.append(error);
        }
      };
    }
    media.onerror = () => {
      const unavailable = document.createElement("small");
      unavailable.textContent = "Preview unavailable · " + filename;
      media.replaceWith(unavailable);
    };
    media.src = api.apiURL("/view?" + query);
    card.append(media);
    if (kind === "video") {
      const label = document.createElement("label");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = !item.mute;
      box.disabled = busy;
      box.setAttribute("aria-label", "Use audio from " + tag);
      box.onchange = () => {
        const updated = items.slice();
        updated[i] = { ...item, mute: !box.checked };
        setFiles(node, updated);
      };
      label.append(box, "Use video audio if present");
      card.append(label);
    }
  }
  return card;
}

function render() {
  const node = app.rootGraphOrUndefined?.nodes?.find(n => n.type === "Magi2AppEncode");
  const host = node && document.querySelector(selector);
  if (!host || !widget(node, "use_references")?.value) {
    panel.remove();
    grid.replaceChildren();
    active = previous = undefined;
    warning.textContent = "";
    return;
  }
  if (panel.parentElement !== host) host.append(panel);
  const items = entries(node);
  const signature = JSON.stringify([items, busy]);
  if (active === node && signature === previous) return;
  if (active !== node) {
    filter.value = "";
    warning.textContent = "";
  }
  active = node;
  previous = signature;
  const ready = !!widget(node, "ref_12") && !!widget(node, "mute_videos");
  if (!ready) warning.textContent = "Restart ComfyUI, refresh the browser and reopen the updated MAGI-2 app.";
  add.disabled = filter.disabled = busy || !ready || items.length >= max;
  add.textContent = items.length === max ? "12 references added" : "+ Add Reference";
  for (const k of kinds) {
    const full = count(items, k) >= types[k].limit;
    if (full && filter.value === k) filter.value = "";
    filter.querySelector('[value="' + k + '"]').disabled = full;
  }
  note.textContent = busy ? "Uploading… wait before running." :
    kinds.map(k => count(items, k) + "/" + types[k].limit + " " + ({image:"images", video:"videos", audio:"audio"})[k]).join(" · ");
  grid.replaceChildren(...(ready ? items.map((_, i) => tile(node, items, i)) : []));
}

panel.querySelector('style').textContent = `
#magi2-ref-panel { padding: 4px 12px 10px; font-size: 13px; line-height: 1.4; min-width: 0; width: 100%; box-sizing: border-box; --mr-line: color-mix(in srgb,currentColor 20%,transparent); --mr-bg: color-mix(in srgb,currentColor 5%,transparent) }
#magi2-ref-panel p { margin: 0 0 9px; opacity: .86 }
#magi2-ref-panel .mr-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 6px }
#magi2-ref-panel button, #magi2-ref-panel select { cursor: pointer; color: inherit; font: inherit; background: none; border: 0; padding: 0 }
#magi2-ref-panel button:disabled, #magi2-ref-panel select:disabled { cursor: default; opacity: .62 }
#magi2-ref-panel .mr-toolbar { display: flex; gap: 6px; margin: 8px 0 6px; flex-wrap: wrap }
#magi2-ref-panel select, #magi2-ref-panel .mr-add { padding: 7px 8px; background: var(--mr-bg); border-radius: 7px; border: 1px solid var(--mr-line) }
#magi2-ref-panel select { appearance: auto; font-size: 12px }
#magi2-ref-panel option { color: var(--input-text,#eee); background: var(--comfy-input-bg,#242424) }
#magi2-ref-panel .mr-add { flex: 1 1 auto; border-style: dashed; min-width: 125px; font-weight: 600 }
#magi2-ref-panel .mr-tile { display: grid; grid-template-columns: 1fr 24px; align-items: center; padding: 4px; border: 1px solid var(--mr-line); border-radius: 8px; overflow: hidden; min-width: 0; background: var(--mr-bg) }
#magi2-ref-panel .mr-video, #magi2-ref-panel .mr-audio { grid-column: 1 / -1 }
#magi2-ref-panel .mr-replace { text-align: left; font-size: 12px; padding: 4px; font-weight: 500; overflow-wrap: anywhere }
#magi2-ref-panel .mr-remove { border-radius: 50%; font-size: 17px; line-height: 22px; width: 22px }
#magi2-ref-panel .mr-remove:hover, #magi2-ref-panel .mr-replace:hover { background: var(--mr-line) }
#magi2-ref-panel :focus-visible, #magi2-ref-panel .mr-add:enabled:hover, #magi2-ref-panel .mr-over { outline: 2px solid var(--color-primary,#579ce8); outline-offset: -2px }
#magi2-ref-panel :is(video,audio,img,label,.mr-tile small) { grid-column: 1 / -1; width: 100%; min-width: 0; max-width: 100%; border-radius: 4px; object-fit: contain }
#magi2-ref-panel img { height: 74px; cursor: pointer }
#magi2-ref-panel video { height: 130px; background: #111 }
#magi2-ref-panel audio { height: 34px }
#magi2-ref-panel label { display: flex; align-items: center; gap: 6px; margin: 5px 0 2px; font-size: 12px; cursor: pointer }
#magi2-ref-panel input[type=checkbox] { width: 14px; height: 14px; appearance: auto }
#magi2-ref-panel [role=status] { font-size: 12px; font-variant-numeric: tabular-nums }
#magi2-ref-panel small { font-size: 11px; opacity: .8; overflow-wrap: anywhere }
#magi2-ref-panel .mr-name { white-space: nowrap; text-overflow: ellipsis; overflow: hidden; padding: 0 4px 5px; box-sizing: border-box }
#magi2-ref-panel [role=alert], #magi2-ref-panel .mr-warning { color: #ed8054; overflow-wrap: anywhere }
`;

function schedule() {
  if (frame) return;
  frame = requestAnimationFrame(() => { frame = undefined; render(); });
}

app.registerExtension({
  name: "MAGI2.ReferenceMedia",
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
