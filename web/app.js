const screens = ["topic", "models", "cap", "start", "progress", "results"];

function show(name) {
  for (const screen of screens) {
    document.getElementById(`screen-${screen}`).hidden = screen !== name;
  }
}

async function loadSettings() {
  const data = await fetch("/api/settings").then((r) => r.json());
  const student = document.getElementById("student");
  student.innerHTML = "";
  for (const name of data.students) {
    const option = document.createElement("option");
    option.value = JSON.stringify({ label: name, repo: "" });
    option.textContent = name;
    if (name === data.student) option.selected = true;
    student.appendChild(option);
  }
  document.getElementById("teacher-url").value = data.teacher_url;
  document.getElementById("teacher-model").value = data.teacher_model;
  await loadInstalledModels();
}

async function loadInstalledModels() {
  const student = document.getElementById("student");
  const note = document.getElementById("student-note");
  let data;
  try {
    data = await fetch("/api/models").then((r) => r.json());
  } catch {
    note.textContent = "Could not read the models installed on this PC.";
    return;
  }
  const existing = new Set(
    Array.from(student.options).map((o) => JSON.parse(o.value).repo)
  );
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
    document.getElementById("unavailable-wrap").hidden = false;
    const list = document.getElementById("unavailable");
    list.innerHTML = "";
    for (const model of missing) {
      const item = document.createElement("li");
      item.textContent = `${model.name}: ${model.note}`;
      list.appendChild(item);
    }
  }
  updateStudentNote();
}

function selectedStudent() {
  const raw = document.getElementById("student").value;
  try {
    return JSON.parse(raw);
  } catch {
    return { label: raw, repo: "" };
  }
}

function updateStudentNote() {
  const chosen = selectedStudent();
  const note = document.getElementById("student-note");
  const model = (chosen.label || "").toLowerCase();
  const big = /3b|3\.1b|4b/.test(model);
  note.textContent = chosen.repo
    ? `Trains ${chosen.repo} from Hugging Face. A GGUF cannot be trained directly, so the original weights are used.`
    : big
      ? "3B and up uses 4-bit QLoRA. Expect a slower run and about 14 GB of video memory."
      : "Small enough to train in full precision.";
}

function payload() {
  const chosen = selectedStudent();
  return {
    topic: document.getElementById("topic").value.trim(),
    student: chosen.label,
    student_repo: chosen.repo || "",
    teacher_url: document.getElementById("teacher-url").value.trim(),
    teacher_model: document.getElementById("teacher-model").value.trim(),
    api_key: document.getElementById("api-key").value,
    cap_usd: Number(document.getElementById("cap").value || 0),
    pairs: 200,
    preferences: document.getElementById("preferences").checked,
  };
}

document.getElementById("student").onchange = updateStudentNote;

document.getElementById("to-models").onclick = () => {
  const topic = document.getElementById("topic").value.trim();
  if (topic.length < 3) {
    document.getElementById("topic").focus();
    document.getElementById("topic-help").textContent =
      "Type a real topic, for example 'medieval history' or 'algebra'.";
    return;
  }
  show("models");
};
document.getElementById("back-topic").onclick = () => show("topic");
document.getElementById("to-cap").onclick = () => show("cap");
document.getElementById("back-models").onclick = () => show("models");
document.getElementById("to-start").onclick = () => {
  const body = payload();
  document.getElementById("summary").textContent =
    `${body.topic}. Student: ${body.student}. Cap: $${body.cap_usd.toFixed(2)}. A local teacher costs $0.`;
  document.getElementById("estimate").textContent =
    body.teacher_url.includes("127.0.0.1") || body.teacher_url.includes("localhost")
      ? "Estimate: $0.00 because this teacher is on your PC."
      : "Estimate uses the price table in Settings.";
  show("start");
};
document.getElementById("back-cap").onclick = () => show("cap");

document.getElementById("test-teacher").onclick = async () => {
  const msg = document.getElementById("teacher-msg");
  msg.textContent = "Checking the teacher…";
  const data = await fetch("/api/teacher/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload()),
  }).then((r) => r.json());
  msg.textContent = data.message;
  if (data.ok && data.model) {
    document.getElementById("teacher-model").value = data.model;
  }
};

document.getElementById("start").onclick = async () => {
  const msg = document.getElementById("start-msg");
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
  document.getElementById("progress-title").textContent = payload().topic;
  document.getElementById("progress-msg").textContent = data.run.message;
  show("progress");
};

function renderResults(run) {
  document.getElementById("results-topic").textContent =
    `${run.topic || ""} · ${run.pairs || 0} questions · $${Number(run.spent_usd || 0).toFixed(2)} spent`;
  document.getElementById("score-before").textContent =
    (Number(run.before) || 0).toFixed(1);
  document.getElementById("score-after").textContent =
    (Number(run.after || run.score) || 0).toFixed(1);
  document.getElementById("score-general").textContent =
    (Number(run.general_score) || 0).toFixed(0);
  const improved = Number(run.after || run.score) > Number(run.before);
  document.getElementById("results-msg").textContent = improved
    ? "Kept: the topic score went up on a quiz the training data could not see."
    : "Not kept: it did not beat the model you started with.";
  const box = document.getElementById("answers");
  box.innerHTML = "";
  const rows = run.answers || [];
  const seen = new Set();
  for (const row of rows) {
    if (row.when !== "before" || seen.has(row.q)) continue;
    seen.add(row.q);
    const after = rows.find((r) => r.when === "after" && r.q === row.q);
    const card = document.createElement("div");
    card.className = "answer";
    const title = document.createElement("h2");
    title.textContent = row.q;
    card.appendChild(title);
    for (const [label, text] of [
      ["Before", row.a],
      ["After", after ? after.a : "—"],
      ["Reference", row.expected || ""],
    ]) {
      const wrap = document.createElement("div");
      wrap.className = "pair";
      const tag = document.createElement("div");
      tag.className = "label";
      tag.textContent = label;
      const body = document.createElement("div");
      body.textContent = (text || "").slice(0, 400);
      wrap.appendChild(tag);
      wrap.appendChild(body);
      card.appendChild(wrap);
    }
    box.appendChild(card);
    if (seen.size >= 3) break;
  }
  show("results");
  loadAdapters();
}

document.getElementById("gear").onclick = async () => {
  const data = await fetch("/api/settings").then((r) => r.json());
  document.getElementById("set-url").value = data.teacher_url;
  document.getElementById("set-model").value = data.teacher_model;
  document.getElementById("set-key").value = "";
  const prices = data.price_table || {};
  const first = Object.keys(prices).find((key) => key !== "local") || "gpt-4o-mini";
  const row = prices[first] || { prompt: 0, completion: 0 };
  document.getElementById("set-price-name").value = first;
  document.getElementById("set-price-in").value = row.prompt;
  document.getElementById("set-price-out").value = row.completion;
  document.getElementById("settings-msg").textContent = "";
  document.getElementById("settings").showModal();
};

document.getElementById("save-settings").onclick = async () => {
  const msg = document.getElementById("settings-msg");
  const name = document.getElementById("set-price-name").value.trim();
  const priceIn = Number(document.getElementById("set-price-in").value || 0);
  const priceOut = Number(document.getElementById("set-price-out").value || 0);
  if (name && (priceIn < 0 || priceOut < 0)) {
    msg.textContent = "Prices cannot be negative.";
    return;
  }
  msg.textContent = "Saving…";
  const body = {
    teacher_url: document.getElementById("set-url").value.trim(),
    teacher_model: document.getElementById("set-model").value.trim(),
    api_key: document.getElementById("set-key").value,
    price_table: name ? { [name]: { prompt: priceIn, completion: priceOut } } : {},
  };
  const data = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then((r) => r.json());
  msg.textContent = data.ok ? "Saved on this PC." : data.message;
};

async function loadAdapters() {
  const data = await fetch("/api/adapters").then((r) => r.json());
  const select = document.getElementById("adapter");
  select.innerHTML = "";
  for (const item of data.adapters || []) {
    if (item.is_tiny) continue;
    const option = document.createElement("option");
    option.value = item.path;
    option.textContent = item.name;
    select.appendChild(option);
  }
}

document.getElementById("export").onclick = async () => {
  const msg = document.getElementById("export-msg");
  const path = document.getElementById("adapter").value;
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

loadAdapters();

const events = new EventSource("/api/events");
events.onmessage = (event) => {
  const data = JSON.parse(event.data);
  const gpu = data.gpu || {};
  document.getElementById("hud").textContent =
    `GPU ${gpu.load || 0}% · ${gpu.vram_used || 0}/${gpu.vram_total || 0} GB · ${gpu.temp || 0}°C`;
  const run = data.run;
  const progress = document.getElementById("screen-progress");
  if (!progress.hidden && run) {
    if (run.status === "running" || run.status === "idle") {
      document.getElementById("progress-msg").textContent =
        `${run.message || "Working."} · round ${run.round || 0}/${run.rounds || 1} · $${Number(run.spent_usd || 0).toFixed(2)} · score ${Number(run.score || 0).toFixed(1)}`;
    } else if (run.status === "done") {
      renderResults(run);
    } else if (run.status === "failed") {
      document.getElementById("progress-msg").textContent =
        `Stopped: ${run.error || run.message || "the run could not finish."}`;
    }
  }
};

loadSettings();
show("topic");
