import { app } from "../../scripts/app.js";

const selector = '[data-testid="app-mode-widget-item"][data-widget-key$=":generation_mode"]';
const note = document.createElement("div");
note.id = "magi2-ultra-size";
note.style.cssText = "font-size:12px;line-height:1.45;padding:4px 12px 9px;opacity:.86";
note.setAttribute("role", "status");

function side(n, long) {
  const ratios = [[112,15,7],[128,17,8]];
  for (const [m,up,down] of long ? ratios : ratios.reverse()) if (n % m === 0) return n*up/down;
  // Match the trained-size preset including ties-to-even rounding.
  const t = n*17/128;
  return 16*(t%1===.5 ? 2*Math.round((t-.5)/2) : Math.round(t));
}
const modeName = "Ultra · MAGI-2 Refiner";
const oldName = modeName + " 2.1×";
const state = new WeakMap();
const wide = (w,h) => Math.abs(Math.max(w,h)/Math.min(w,h) - 16/9) <= 0.03 * (16/9);

function setSize(node, [w,h]) {
  const graph = node.graph;
  graph?.beforeChange?.();
  try {
    for (const [name,value] of [["width",w],["height",h]]) {
      const widget = node.widgets.find(v => v.name === name);
      const old = widget.value;
      if (old === value) continue;
      widget.value = value;
      widget.callback?.(value);
      node.onWidgetChanged?.(name,value,old,widget);
    }
  } finally {
    graph?.afterChange?.();
    graph?.setDirtyCanvas?.(true,true);
  }
}

// Set the 512p base once when entering Ultra. Explicit
// edits in Ultra survive a save/reload. Other modes retain their own size.
function syncMode(node, ultra, w, h) {
  let s = state.get(node);
  if (!s) {
    s = {ultra};
    state.set(node,s);
    return;
  }
  if (ultra === s.ultra) return;
  s.ultra = ultra;
  if (ultra) {
    s.previous = [w,h];
    if (wide(w,h)) setSize(node, w > h ? [896,512] : [512,896]);
  } else if (s.previous) {
    const old = s.previous;
    s.previous = undefined;
    setSize(node,old);
  }
}
function render() {
  const node = app.rootGraphOrUndefined?.nodes?.find(n => n.type === "Magi2AppModeSampler");
  const host = node && document.querySelector(selector);
  if (!host) { note.remove(); return; }
  const get = name => node.widgets?.find(w => w.name === name)?.value;
  const ultra = get("generation_mode") === modeName;
  if (!get("width") || !get("height") || !get("generation_mode")) return;
  syncMode(node,ultra,Number(get("width")),Number(get("height")));
  if (!ultra) { note.remove(); return; }

  const w = Number(get("width")), h = Number(get("height"));
  let x = side(w,w>h), y = side(h,h>w);
  if (wide(w,h)) [x,y] = w>h ? [1920,1080] : [1080,1920];
  const text = w + ' × ' + h + ' → ' + x + ' × ' + y + ' at 25 fps';
  if (note.textContent !== text) note.textContent = text;
  if (note.parentNode !== host) host.append(note);
}
let frame;
function schedule() {
  if (!frame) frame = requestAnimationFrame(() => { frame = undefined; render(); });
}
app.registerExtension({
  name:"MAGI2.UltraSize",
  beforeConfigureGraph(graph) {
    // Keep earlier saved apps usable after removing the fixed-multiplier label.
    for (const n of graph?.nodes ?? []) {
      if (n.type !== "Magi2AppModeSampler") continue;
      if (n.widgets_values_named?.generation_mode === oldName) n.widgets_values_named.generation_mode = modeName;
      if (Array.isArray(n.widgets_values)) n.widgets_values = n.widgets_values.map(v => v === oldName ? modeName : v);
    }
  },
  afterConfigureGraph:schedule,
  setup() {
    const keys = ["generation_mode", "width", "height"];
    const fields = keys.map(k => '[data-testid="app-mode-widget-item"][data-widget-key$=":' + k + '"]').join(",");
    new MutationObserver(changes => {
      if (changes.some(c => !note.contains(c.target) && (c.target.parentElement?.closest(fields) ||
          c.target.closest?.(fields) || Array.from(c.addedNodes).some(n => n.matches?.(selector) || n.querySelector?.(selector))))) schedule();
    }).observe(document.body,{subtree:true,childList:true,characterData:true});
    for (const event of ["click","input","change","pointerup","keyup"]) {
      document.addEventListener(event,e => { if(e.target.closest?.(fields)) schedule(); },true);
    }
    schedule();
  }
});
