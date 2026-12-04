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
    option.value = name;
    option.textContent = name;
    if (name === data.student) option.selected = true;
    student.appendChild(option);
  }
  document.getElementById("teacher-url").value = data.teacher_url;
  document.getElementById("teacher-model").value = data.teacher_model;
}

function payload() {
  return {
    topic: document.getElementById("topic").value.trim(),
    student: document.getElementById("student").value,
    teacher_url: document.getElementById("teacher-url").value.trim(),
    teacher_model: document.getElementById("teacher-model").value.trim(),
    api_key: document.getElementById("api-key").value,
    cap_usd: Number(document.getElementById("cap").value || 0),
    pairs: 200,
  };
}

document.getElementById("to-models").onclick = () => {
  if (!document.getElementById("topic").value.trim()) {
    document.getElementById("topic").focus();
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

document.getElementById("gear").onclick = () => document.getElementById("settings").showModal();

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
    document.getElementById("progress-msg").textContent =
      `${run.message || "Working."} · round ${run.round || 0}/${run.rounds || 1} · $${Number(run.spent_usd || 0).toFixed(2)} · score ${Number(run.score || 0).toFixed(1)}`;
  }
};

loadSettings();
show("topic");
