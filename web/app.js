// EasyDistill front end. Plain JS, no build step, served from the local server.

const SCREENS = ["topic", "models", "cap", "start", "progress", "results", "history"];
const STEP_ORDER = ["topic", "models", "cap", "start"];
let currentRun = null;
let activeView = "new";
let liveTimer = null;

const $ = (id) => document.getElementById(id);

function showScreen(name) {
  for (const screen of SCREENS) {
    const node = document.getElementById(`screen-${screen}`);
    if (node) node.hidden = screen !== name;
  }
  const inSteps = STEP_ORDER.includes(name);
  document.getElementById("view-new").hidden = !inSteps;
  if (inSteps) {
    activeView = "new";
    $("nav-new").classList.add("active");
    $("nav-history").classList.remove("active");
    const index = STEP_ORDER.indexOf(name);
    document.querySelectorAll("#stepbar li").forEach((li, i) => {
      li.classList.toggle("active", i === index);
      li.classList.toggle("done", i < index);
    });
  } else if (name === "history") {
    activeView = "history";
    $("nav-history").classList.add("active");
    $("nav-new").classList.remove("active");
  }
  if (name !== "progress") $("stop").disabled = false;
}

function startNewRun() {
  showScreen("topic");
}

// ---------------------------------------------------------------- settings
async function loadSettings() {
  const data = await fetch("/api/settings").then((r) => r.json());
  const student = $("student");
  student.innerHTML = "";
  for (const name of data.students) {
    const option = document.createElement("option");
    option.value = JSON.stringify({ label: name, repo: "" });
    option.textContent = name;
    if (name === data.student) option.selected = true;
    student.appendChild(option);
  }
  $("teacher-url").value = data.teacher_url;
  $("teacher-model").value = data.teacher_model;
  await loadInstalledModels();
}

function selectedStudent() {
  try {
    return JSON.parse($("student").value);
  } catch {
    return { label: $("student").value, repo: "" };
  }
}

function studentForRun() {
  const typed = $("student-repo").value.trim();
  if (typed) return { label: typed.split("/").pop(), repo: typed, params: null };
  return selectedStudent();
}

async function loadInstalledModels() {
  const student = $("student");
  const note = $("student-note");
  let data;
  try {
    data = await fetch("/api/models").then((r) => r.json());
  } catch {
    note.textContent = "Could not read the models installed on this PC.";
    return;
  }
  const existing = new Set(Array.from(student.options).map((o) => JSON.parse(o.value).repo));
  const group = document.createElement("optgroup");
  group.label = "Already on this PC (trains the original weights)";
  for (const model of data.trainable || []) {
    if (existing.has(model.repo)) continue;
    const option = document.createElement("option");
    option.value = JSON.stringify({ label: model.repo, repo: model.repo, params: model.params_b });
    option.textContent = `${model.name} → ${model.repo}`;
    group.appendChild(option);
  }
  if (group.children.length) student.appendChild(group);

  const missing = data.unavailable || [];
  if (missing.length) {
    $("unavailable-wrap").hidden = false;
    const list = $("unavailable");
    list.innerHTML = "";
    for (const model of missing) {
      const item = document.createElement("li");
      item.textContent = `${model.name}: ${model.note}`;
      list.appendChild(item);
    }
  }
  updateStudentNote();
}

function updateStudentNote() {
  const chosen = selectedStudent();
  const note = $("student-note");
  if (chosen.repo) {
    note.textContent = `Trains ${chosen.repo} from Hugging Face. A GGUF cannot be trained directly, so the original weights are used.`;
    return;
  }
  const label = (chosen.label || "").toLowerCase();
  const big = /3b|3\.1b|4b/.test(label);
  note.textContent = big
    ? "3B and up uses 4-bit QLoRA. Expect a slower run and about 14 GB of video memory."
    : "Small enough to train in full precision.";
}

// ---------------------------------------------------------------- payload
function payload() {
  const student = studentForRun();
  return {
    topic: $("topic").value.trim(),
    student: student.label,
    student_repo: student.repo || "",
    teacher_url: $("teacher-url").value.trim(),
    teacher_model: $("teacher-model").value.trim(),
    api_key: $("api-key").value,
    cap_usd: Number($("cap").value || 0),
    pairs: Number($("pairs").value || 200),
    preferences: $("preferences").checked,
    use_reference: $("use-reference").checked,
    rounds: Number($("rounds").value || 1),
    epochs: Number($("epochs").value || 1),
    lr: Number($("lr").value || 0.0001),
  };
}

function money(value) {
  return `$${Number(value || 0).toFixed(2)}`;
}

// ---------------------------------------------------------------- navigation
$("to-models").onclick = () => {
  const topic = $("topic").value.trim();
  if (topic.length < 3) {
    $("topic").focus();
    $("topic-help").textContent = "Type a real topic, for example 'medieval history' or 'algebra'.";
    return;
  }
  $("topic-help").textContent = "";
  showScreen("models");
};
$("back-topic").onclick = () => showScreen("topic");
$("to-cap").onclick = () => {
  showScreen("cap");
  refreshEstimate();
};
$("back-models").onclick = () => showScreen("models");
$("back-cap").onclick = () => showScreen("cap");
$("nav-new").onclick = () => showScreen("topic");
$("nav-history").onclick = () => loadHistory();
$("again").onclick = () => showScreen("topic");
$("history-new").onclick = () => showScreen("topic");
$("back-history").onclick = () => loadHistory();

document.querySelectorAll("#topic-chips .chip").forEach((chip) => {
  chip.onclick = () => {
    $("topic").value = chip.textContent;
    $("topic").focus();
  };
});

$("student").onchange = updateStudentNote;

$("to-start").onclick = () => {
  const body = payload();
  const isLocal = /127\.0\.0\.1|localhost/.test(body.teacher_url);
  const lines = [
    `<b>${escapeHtml(body.topic)}</b>`,
    `<span>Student:</span> ${escapeHtml(body.student_repo || body.student)}`,
    `<span>Teacher:</span> ${escapeHtml(body.teacher_model || "whatever is loaded")} at ${escapeHtml(body.teacher_url)}`,
    `<span>Cap:</span> ${money(body.cap_usd)}${isLocal ? " (this teacher is free)" : ""}`,
    `<span>Questions:</span> ${body.pairs} · <span>Rounds:</span> ${body.rounds} · <span>Epochs:</span> ${body.epochs}`,
    body.preferences ? "<span>Preference rounds:</span> on" : "",
    body.use_reference ? "<span>Your books:</span> used as optional notes" : "",
  ].filter(Boolean);
  $("summary").innerHTML = lines.join("<br>");
  $("estimate").textContent = isLocal
    ? "Estimated cost: $0.00, because the teacher runs on this PC."
    : "Estimated cost uses the price rows in Settings.";
  $("start-msg").textContent = "";
  showScreen("start");
};

async function refreshEstimate() {
  const body = payload();
  const isLocal = /127\.0\.0\.1|localhost/.test(body.teacher_url);
  if (isLocal) {
    $("estimate").textContent = "Estimated cost: $0.00, because the teacher runs on this PC.";
    return;
  }
  try {
    const data = await fetch("/api/estimate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => r.json());
    $("estimate").textContent = data.ok
      ? `Estimated cost: ${money(data.usd)} for about ${data.calls} teacher calls.`
      : data.message;
  } catch {
    $("estimate").textContent = "Could not estimate the cost.";
  }
}

// ---------------------------------------------------------------- teacher test
$("test-teacher").onclick = async () => {
  const msg = $("teacher-msg");
  msg.textContent = "Checking the teacher…";
  const data = await fetch("/api/teacher/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload()),
  }).then((r) => r.json());
  msg.textContent = data.message;
  if (data.ok && data.model) $("teacher-model").value = data.model;
};

// ---------------------------------------------------------------- start
$("start").onclick = async () => {
  const msg = $("start-msg");
  msg.textContent = "Starting…";
  const data = await fetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload()),
  }).then((r) => r.json());
  if (!data.ok) {
    msg.textContent = data.message;
    return;
  }
  currentRun = data.run;
  currentRun.topic = payload().topic;
  $("progress-title").textContent = payload().topic;
  $("progress-msg").textContent = data.run.message || "Starting…";
  $("timeline").innerHTML = "";
  $("live-scores").hidden = true;
  showScreen("progress");
};

$("stop").onclick = async () => {
  const data = await fetch("/api/runs/stop", { method: "POST" }).then((r) => r.json());
  $("progress-msg").textContent = data.message;
  $("stop").disabled = true;
};

// ---------------------------------------------------------------- progress
const STAGE_LABELS = [
  [/loading the teacher/i, "Loading the teacher"],
  [/quiz/i, "Writing the held-out quiz"],
  [/planning|subtopic/i, "Planning the topic"],
  [/questions|writing/i, "Writing questions"],
  [/scoring current/i, "Scoring the starting model"],
  [/freeing|teacher loaded/i, "Freeing video memory"],
  [/training/i, "Training"],
  [/scoring new/i, "Scoring the new model"],
  [/preference/i, "Preference rounds"],
  [/done|finished/i, "Done"],
];

function stageName(message) {
  // The old pushStage helper is gone; the timeline now comes from the stages
  // the server records, which survives a page reload.
  for (const [pattern, label] of STAGE_LABELS) {
    if (pattern.test(message || "")) return label;
  }
  return "Working";
}

function renderProgress(run) {
  if (!run) return;
  const message = run.message || "";
  $("progress-msg").textContent = message;
  $("stat-round").textContent = `${run.round || 0}/${run.rounds || 1}`;
  $("stat-pairs").textContent = run.pairs || 0;
  $("stat-spent").textContent = money(run.spent_usd);
  $("stat-score").textContent = Number(run.score || 0).toFixed(1);

  // Build the timeline from the stages the server recorded, so a refresh or a
  // reopened page still shows the whole path.
  const recorded = (run.stages || []).map(stageName);
  const current = stageName(message);
  const list = $("timeline");
  const wanted = recorded.filter((label, index) => recorded.indexOf(label) === index);
  if (!wanted.includes(current)) wanted.push(current);
  if (list.dataset.signature !== wanted.join("|")) {
    list.dataset.signature = wanted.join("|");
    list.innerHTML = "";
    wanted.forEach((label, index) => {
      const li = document.createElement("li");
      li.textContent = label;
      li.className = index === wanted.length - 1 ? "now" : "done";
      list.appendChild(li);
    });
  }

  const topics = Math.max(1, run.rounds || 1);
  const fraction = Math.min(1, (Number(run.round || 0) + 0.35) / topics);
  $("meter").style.width = `${Math.round(fraction * 100)}%`;

  if (run.before != null && Number(run.before) > 0 && run.after != null) {
    $("live-scores").hidden = false;
    $("live-before").textContent = Number(run.before).toFixed(1);
    $("live-after").textContent = Number(run.after).toFixed(1);
    $("live-general").textContent = Number(run.general_score || run.general || 0).toFixed(0);
  }
}

// ---------------------------------------------------------------- results
function renderResults(run) {
  const before = Number(run.before || 0);
  const after = Number(run.after ?? run.score ?? 0);
  $("results-topic").textContent =
    `${run.topic || ""} · ${run.pairs || 0} questions · ${money(run.spent_usd)} spent · ${run.minutes ? run.minutes + " min" : ""}`;
  $("score-before").textContent = before.toFixed(1);
  $("score-after").textContent = after.toFixed(1);
  $("score-general").textContent = Number(run.general || run.general_score || 0).toFixed(0);
  $("results-msg").textContent =
    after > before
      ? "Kept: the topic score went up on a quiz the training data could not see."
      : "Not kept: it did not beat the model you started with.";

  const box = $("answers");
  box.innerHTML = "";
  const rows = run.answers || [];
  const seen = new Set();
  for (const row of rows) {
    if (row.when !== "before" || seen.has(row.q)) continue;
    seen.add(row.q);
    const afterRow = rows.find((r) => r.when === "after" && r.q === row.q);
    box.appendChild(answerCard(row.q, row.a, afterRow ? afterRow.a : "—", row.expected || ""));
    if (seen.size >= 3) break;
  }
  if (!seen.size) {
    box.innerHTML = '<p class="quiet">This run did not reach the answer comparison.</p>';
  }
  showScreen("results");
  loadAdapters();
}

function answerCard(question, before, after, reference) {
  const card = document.createElement("div");
  card.className = "answer";
  const title = document.createElement("h3");
  title.textContent = question;
  card.appendChild(title);
  for (const [label, text, cls] of [
    ["Before", before, "before"],
    ["After", after, "after"],
    ["Reference", reference, "ref"],
  ]) {
    if (!text) continue;
    const wrap = document.createElement("div");
    wrap.className = "pair";
    const tag = document.createElement("div");
    tag.className = "label";
    tag.textContent = label;
    const body = document.createElement("div");
    body.className = `body ${cls}`;
    body.textContent = text.slice(0, 500);
    wrap.append(tag, body);
    card.appendChild(wrap);
  }
  return card;
}

// ---------------------------------------------------------------- history
async function loadHistory() {
  showScreen("history");
  const list = $("history-list");
  list.innerHTML = '<p class="quiet">Loading…</p>';
  let data;
  try {
    data = await fetch("/api/runs").then((r) => r.json());
  } catch {
    list.innerHTML = '<p class="quiet">Could not read the run history.</p>';
    return;
  }
  const rows = data.runs || [];
  if (!rows.length) {
    list.innerHTML = '<p class="quiet">No runs yet. Start one from the New run tab.</p>';
    return;
  }
  list.innerHTML = "";
  for (const row of rows) {
    const item = document.createElement("div");
    item.className = "history-row";
    const status = row.status || "done";
    const after = row.after == null ? "—" : Number(row.after).toFixed(1);
    const before = row.before == null ? "—" : Number(row.before).toFixed(1);
    item.innerHTML = `
      <div class="grow">
        <div class="topic">${escapeHtml(row.topic || "Untitled run")}</div>
        <div class="meta">${escapeHtml(row.student || "")} · ${row.started || ""} · ${row.minutes || 0} min</div>
      </div>
      <span class="badge ${status}">${status}</span>
      <div class="num"><strong>${before} → ${after}</strong><span>score</span></div>`;
    item.onclick = () => openRun(row.id);
    list.appendChild(item);
  }
}

async function openRun(id) {
  const data = await fetch(`/api/runs/${id}`).then((r) => r.json());
  if (!data.ok) return;
  renderResults(data.run);
}

// ---------------------------------------------------------------- adapters
async function loadAdapters() {
  const data = await fetch("/api/adapters").then((r) => r.json());
  const select = $("adapter");
  select.innerHTML = "";
  for (const item of data.adapters || []) {
    if (item.is_tiny) continue;
    const option = document.createElement("option");
    option.value = item.path;
    option.textContent = item.name;
    select.appendChild(option);
  }
  if (!select.options.length) {
    const option = document.createElement("option");
    option.textContent = "No saved models yet";
    option.value = "";
    select.appendChild(option);
  }
}

$("export").onclick = async () => {
  const msg = $("export-msg");
  const path = $("adapter").value;
  if (!path) {
    msg.textContent = "Train a model first, then it will appear here.";
    return;
  }
  msg.textContent = "Merging and converting. This takes a few minutes and does not use the GPU.";
  const data = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ adapter_path: path, quant: "Q4_K_M" }),
  }).then((r) => r.json());
  msg.textContent = data.message;
};

// ---------------------------------------------------------------- settings dialog
$("gear").onclick = async () => {
  const data = await fetch("/api/settings").then((r) => r.json());
  $("set-url").value = data.teacher_url;
  $("set-model").value = data.teacher_model;
  $("set-key").value = "";
  const prices = data.price_table || {};
  const first = Object.keys(prices).find((key) => key !== "local") || "gpt-4o-mini";
  const row = prices[first] || { prompt: 0, completion: 0 };
  $("set-price-name").value = first;
  $("set-price-in").value = row.prompt;
  $("set-price-out").value = row.completion;
  $("settings-msg").textContent = "";
  $("settings").showModal();
};

$("save-settings").onclick = async () => {
  const msg = $("settings-msg");
  const name = $("set-price-name").value.trim();
  const priceIn = Number($("set-price-in").value || 0);
  const priceOut = Number($("set-price-out").value || 0);
  if (name && (priceIn < 0 || priceOut < 0)) {
    msg.textContent = "Prices cannot be negative.";
    return;
  }
  msg.textContent = "Saving…";
  const data = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      teacher_url: $("set-url").value.trim(),
      teacher_model: $("set-model").value.trim(),
      api_key: $("set-key").value,
      price_table: name ? { [name]: { prompt: priceIn, completion: priceOut } } : {},
    }),
  }).then((r) => r.json());
  msg.textContent = data.ok ? "Saved on this PC." : data.message;
};

// ---------------------------------------------------------------- live events
const events = new EventSource("/api/events");
events.onmessage = (event) => {
  let data;
  try {
    data = JSON.parse(event.data);
  } catch {
    return;
  }
  const gpu = data.gpu || {};
  $("hud").innerHTML =
    `<span class="dot ${gpu.load > 40 ? "live" : ""}"></span> GPU ${gpu.load || 0}% · ${gpu.vram_used || 0}/${gpu.vram_total || 0} GB · ${gpu.temp || 0}°C`;

  const run = data.run;
  if (!run) return;
  currentRun = run;
  if (!$("screen-progress").hidden) {
    if (run.status === "running" || run.status === "queued") {
      renderProgress(run);
    } else if (run.status === "done") {
      $("stop").disabled = true;
      renderResults(run);
    } else if (run.status === "failed" || run.status === "stopped") {
      $("stop").disabled = true;
      $("progress-msg").textContent =
        `Stopped: ${run.error || run.message || "the run could not finish."}`;
    }
  }
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

// ---------------------------------------------------------------- boot
loadSettings();
showScreen("topic");
