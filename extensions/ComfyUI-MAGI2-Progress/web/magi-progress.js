import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// ComfyUI 1.62 App view. Leave the graph, run button and native bar untouched.
const anchor = '[data-testid="linear-run-button"]';
const jobs = new Map();
const stages = {
  Magi2AppEncode: "Encoding inputs",
  Magi2AppSampler: "Sampling",
  Magi2AppModeSampler: "Sampling",
  Magi2AppModeDecode: "Decoding video and audio",
  AtomicMagi2Encode: "Encoding prompt",
  AtomicMagi2Sampler: "Sampling",
  AtomicMagi2Decode: "Decoding video and audio",
  CreateVideo: "Assembling video",
  SaveVideo: "Saving video",
};
const panel = document.createElement("section");
panel.id = "magi2-app-progress";
panel.setAttribute("aria-label", "MAGI-2 progress");
panel.innerHTML = `
  <style>
    #magi2-app-progress {
      flex: none; padding: 8px 16px 10px; font: inherit;
      font-size: 13px; font-variant-numeric: tabular-nums;
      --magi-accent: var(--color-primary, #459cee);
    }
    #magi2-app-progress .magi-row {
      display: flex; align-items: baseline; flex-wrap: wrap; gap: 2px 10px;
      justify-content: space-between; line-height: 1.5;
    }
    #magi2-app-progress .magi-value { opacity: .82; }
    #magi2-app-progress .magi-track {
      height: 7px; margin-top: 7px; overflow: hidden; border-radius: 8px;
      background: color-mix(in srgb, currentColor 15%, transparent);
    }
    #magi2-app-progress .magi-fill {
      height: 100%; border-radius: inherit; background: var(--magi-accent);
      transition: width .22s ease-out;
    }
    #magi2-app-progress[data-mode="busy"] .magi-fill {
      animation: magi2-sweep 1.6s ease-in-out infinite alternate;
    }
    #magi2-app-progress[data-mode="done"] { --magi-accent: #22b883; }
    @keyframes magi2-sweep { from { transform: translateX(0) } to { transform: translateX(200%) } }
    @media (prefers-reduced-motion: reduce) {
      #magi2-app-progress .magi-fill { animation: none !important; transition: none }
    }
  </style>
  <div class="magi-row">
    <strong role="status"></strong>
    <span class="magi-value"></span>
  </div>
  <div class="magi-track" role="progressbar" aria-label="MAGI-2">
    <div class="magi-fill"></div>
  </div>`;

function display(label, detail = "", percent = 0, mode = "idle") {
  const track = panel.querySelector(".magi-track");
  const title = panel.querySelector("strong");
  if (title.textContent !== label) title.textContent = label;
  panel.querySelector(".magi-value").textContent = detail;
  panel.dataset.mode = mode;
  track.setAttribute("aria-label", "MAGI-2 · " + label);
  if (mode === "busy") track.removeAttribute("aria-valuenow");
  else track.setAttribute("aria-valuenow", String(percent));
  track.firstElementChild.style.width = mode === "busy" ? "33.33%" : percent + "%";
}

function render() {
  const run = document.querySelector(anchor);
  const graph = app.rootGraphOrUndefined ?? app.graph;
  const sampler = graph?.nodes?.find(n => stages[n.type] === "Sampling");
  if (!run || !sampler) {
    panel.remove();
    return;
  }
  if (run.previousElementSibling !== panel) run.before(panel);
  const job = jobs.get(graph.id);
  if (!job) return display("MAGI-2", "Ready");
  if (job.end) {
    const ok = job.end === "Complete";
    return display(job.end, ok ? "100%" : "", ok ? 100 : 0, ok ? "done" : "idle");
  }
  const running = Object.entries(job.nodes).find(([, n]) => n.state === "running");
  if (!running) return display("Preparing video", "", 0, "busy");
  const [id, state] = running;
  const active = graph.getNodeById(state.display_node_id ?? id);
  const type = active?.type;
  const label = stages[type] ?? "Processing";
  if (type === "Magi2AppModeDecode" && state.max === 1000 &&
      sampler.widgets?.find(w => w.name === "generation_mode")?.value?.startsWith("Ultra")) {
    if (state.value >= 1000) return display("Decoding refined video and audio", "", 0, "busy");
    if (state.value <= 1) return display("Preparing MAGI-2 refiner", "", 0, "busy");
    const pct = Math.round(state.value / 10);
    return display("Refining with MAGI-2", pct + "%", pct, "sampling");
  }
  if (type === "Magi2AppModeDecode" && state.max > 1 && state.value > 0 &&
      sampler.widgets?.find(w => w.name === "generation_mode")?.value?.startsWith("Fast")) {
    const pct = Math.min(100, Math.round(state.value / state.max * 100));
    return display("Interpolating with Google FILM", pct + "%", pct, "sampling");
  }
  if (label !== "Sampling" || !(state.max > 0) || !state.value) {
    return display(label, "", 0, "busy");
  }

  // The running job reports 40 layer ticks per Triton step (240, 320, 640
  // for the app presets). Native reports whole steps, including 40 or 80.
  // The editable Euler widget may still read 16 during another preset.
  const engine = active.widgets?.find(w => w.name === "engine")?.value;
  const layerTicks = state.max % 40 === 0 && (state.max > 100 || engine === "Triton");
  const ticksPerStep = layerTicks ? 40 : 1;
  const steps = state.max / ticksPerStep;
  const ratio = Math.min(1, Math.max(0, state.value / state.max));
  const pct = ratio === 1 ? 100 : Math.min(99.9, Math.round(ratio * 1000) / 10);
  const current = Math.min(steps, Math.ceil(state.value / ticksPerStep));
  const step = 'Step ' + current + ' of ' + steps + ' · ';
  display(label, step + pct + "%", pct, "sampling");
}

let frame;
function schedule() {
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = undefined;
    render();
  });
}

function update({ detail }, end) {
  const { workflow_id: id, prompt_id: prompt, nodes } = detail;
  if (!id || !prompt) return;
  const previous = jobs.get(id);
  if (end && previous?.prompt !== prompt) return;
  if (!previous && jobs.size >= 32) jobs.delete(jobs.keys().next().value);
  jobs.set(id, {
    prompt, end, nodes: end ? {} : (nodes ?? {}),
  });
  schedule();
}

app.registerExtension({
  name: "MAGI2.AppProgress",
  afterConfigureGraph: schedule,
  setup() {
    api.addEventListener("execution_start", e => update(e));
    api.addEventListener("progress_state", e => update(e));
    api.addEventListener("execution_success", e => update(e, "Complete"));
    api.addEventListener("execution_error", e => update(e, "Generation failed"));
    api.addEventListener("execution_interrupted", e => update(e, "Interrupted"));
    api.addEventListener("reconnecting", () => { jobs.clear(); schedule(); });
    // The App controls mount independently of workflow loading and tab changes.
    new MutationObserver(records => {
      for (const change of records) {
        for (const node of change.addedNodes) {
          if (node.nodeType === 1 && (node.matches(anchor) || node.querySelector(anchor))) {
            schedule();
            return;
          }
        }
      }
    }).observe(document.body, { childList: true, subtree: true });
    schedule();
  },
});
