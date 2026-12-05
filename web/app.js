// DistillStudio front end. Plain JS, no build step, served from the local server.

const SCREENS = ["topic", "models", "cap", "start", "review", "progress", "results", "history"];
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
function showVersion(version) {
  // One value, read from the server, which reads it from
  // distillstudio/__init__.py. There is no second copy to drift.
  const text = version ? `DistillStudio ${version}` : "";
  const badge = $("app-version");
  if (badge) badge.textContent = version ? `v${version}` : "";
  const about = $("about-version");
  if (about) about.textContent = text || "DistillStudio";
}

async function loadSettings() {
  const data = await fetch("/api/settings").then((r) => r.json());
  showVersion(data.version);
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
  await loadMyModels();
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
  if (typed) return { label: typed.split("/").pop(), repo: typed, params: null, parent: "" };
  return selectedStudent();
}

async function loadMyModels() {
  const student = $("student");
  let data;
  try {
    data = await fetch("/api/my-models").then((r) => r.json());
  } catch {
    return;
  }
  const models = data.models || [];
  if (!models.length) return;
  const group = document.createElement("optgroup");
  group.label = "My Models (already trained here)";
  for (const card of models) {
    const option = document.createElement("option");
    option.value = JSON.stringify({
      label: card.name,
      repo: card.base_repo,
      params: null,
      parent: card.name,
      adapter: card.adapter,
    });
    const learned = (card.topics || []).map((t) => `${t.topic} ${Number(t.after || 0).toFixed(0)}`).join(", ");
    option.textContent = `${card.name} — ${learned}`;
    group.appendChild(option);
  }
  student.appendChild(group);
}

async function loadInstalledModels() {
  const student = $("student");
  const note = $("student-note");
  const details = $("unavailable-wrap");
  const list = $("unavailable");
  let data;
  try {
    data = await fetch("/api/models").then((r) => r.json());
  } catch {
    note.textContent = "Could not read the models installed on this PC.";
    return;
  }
  const trainable = data.trainable || [];
  const missing = data.unavailable || [];

  // Show every installed model, including the ones that cannot be a student, so
  // "where is my model?" is answerable without guessing.
  let installed = 0;
  for (const model of trainable) {
    installed += 1;
    const option = document.createElement("option");
    option.value = JSON.stringify({ label: model.repo, repo: model.repo, params: model.params_b });
    option.textContent = `${model.name} (${model.params_b}B)`;
    option.title = model.note || "";
    student.appendChild(option);
  }
  for (const model of missing) {
    installed += 1;
    const option = document.createElement("option");
    option.value = JSON.stringify({ label: model.name, repo: "", params: model.params_b, disabled: true });
    option.textContent = `${model.name} (${model.params_b}B) — cannot train: too big for this card`;
    option.disabled = true;
    student.appendChild(option);
  }

  const summary = $("student-summary");
  if (summary) {
    summary.textContent = installed
      ? `Found ${installed} model${installed === 1 ? "" : "s"} on this PC: ${trainable.length} can be trained, ${missing.length} cannot.`
      : "No models found in LM Studio or Ollama.";
  }

  if (missing.length) {
    details.hidden = false;
    list.innerHTML = "";
    for (const model of missing) {
      const item = document.createElement("li");
      item.innerHTML = `<b>${escapeHtml(model.name)}</b> (${model.params_b}B): ${escapeHtml(model.note)}`;
      list.appendChild(item);
    }
    details.open = true;
  } else {
    details.hidden = true;
  }
  updateStudentNote();
}

function updateStudentNote() {
  const chosen = selectedStudent();
  const note = $("student-note");
  if (chosen.parent) {
    note.textContent =
      `${chosen.name || chosen.label} is one of your saved models. This run adds a topic to it and keeps the earlier ones.`;
    return;
  }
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
    parent_model: student.parent || "",
    teacher_url: $("teacher-url").value.trim(),
    teacher_model: $("teacher-model").value.trim(),
    api_key: $("api-key").value,
    cap_usd: Number($("cap").value || 0),
    pairs: Number($("pairs").value || 200),
    preferences: $("preferences").checked,
    use_reference: $("use-reference").checked,
    rounds: Number($("rounds").value || 1),
    epochs: Number($("epochs").value || 1),
    lr: Number($("lr").value || 0.00002),
    skip_review: $("skip-review").checked,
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

async function refreshEstimate() {
  const body = payload();
  const box = $("price-box");
  const next = $("to-start");
  try {
    const data = await fetch("/api/estimate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => r.json());

    if (data.needs_price) {
      // Never show $0 for a teacher whose price we do not know.
      box.hidden = false;
      $("price-msg").textContent = data.message;
      $("estimate").textContent = "";
      next.disabled = true;
      $("price-in").focus();
      return;
    }
    box.hidden = true;
    next.disabled = false;
    $("estimate").textContent = data.free
      ? "Estimated cost: $0.00, because the teacher runs on this PC."
      : `Estimated cost: ${money(data.usd)} for about ${data.calls} teacher calls.`;
  } catch {
    $("estimate").textContent = "Could not estimate the cost.";
  }
}

async function saveUnknownPrice() {
  const body = payload();
  const promptPrice = Number($("price-in").value || 0);
  const answerPrice = Number($("price-out").value || 0);
  if (promptPrice <= 0 && answerPrice <= 0) {
    $("price-msg").textContent =
      "Enter at least one non-zero price. Leaving both at zero is how a cloud bill gets out of control.";
    return false;
  }
  const data = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      price_table: {
        [body.teacher_model || "cloud teacher"]: {
          prompt: promptPrice,
          completion: answerPrice,
        },
      },
    }),
  }).then((r) => r.json());
  if (!data.ok) {
    $("price-msg").textContent = data.message;
    return false;
  }
  return true;
}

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
  $("start-msg").textContent = "";
  showScreen("start");
};

$("price-in").onchange = saveUnknownPrice;
$("price-out").onchange = saveUnknownPrice;

// ---------------------------------------------------------------- teacher test
$("test-teacher").onclick = async () => {
  const msg = $("teacher-msg");
  msg.textContent = "Checking the teacher…";
  msg.className = "quiet";
  const data = await fetch("/api/teacher/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload()),
  }).then((r) => r.json());
  msg.textContent = data.message;
  msg.className = data.ok ? "quiet" : "warn";
  if (data.ok && data.model) {
    $("teacher-model").value = data.model;
    // Show the address that actually works, so a missing /v1 is not a mystery.
    if (data.base_url) $("teacher-url").value = data.base_url;
  }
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
    // A refusal almost always means another run is live. Name it, so the message
    // is not a dead end; the bar above already shows it and can abort or pause.
    const live = currentRun && currentRun.status === "running" ? currentRun : null;
    msg.textContent = live
      ? `“${live.topic}” is already going (${live.round}/${live.rounds || 1}). Use the bar at the top to pause or abort it, or press it to see the run.`
      : data.message;
    return;
  }
  currentRun = data.run;
  currentRun.topic = payload().topic;
  renderRunBar(currentRun);
  $("progress-title").textContent = payload().topic;
  $("progress-msg").textContent = data.run.message || "Starting…";
  $("timeline").innerHTML = "";
  $("live-scores").hidden = true;
  showScreen("progress");
};

// ---------------------------------------------------------------- quiz review
let reviewItems = [];

function labelBadge(item) {
  const label = item.label || "unverified";
  const text =
    label === "source-backed" ? "Source-backed"
      : label === "computed" ? "Computed"
        : "Unverified";
  return `<span class="badge ${label}">${text}</span>`;
}

function renderReview(data) {
  reviewItems = (data.items || []).map((item) => ({ ...item }));
  const list = $("review-list");
  list.innerHTML = "";
  const topicItems = reviewItems.filter((i) => i.group === "topic");
  const counts = { "source-backed": 0, computed: 0, unverified: 0 };
  for (const item of topicItems) counts[item.label || "unverified"] += 1;
  $("review-summary").textContent =
    `${topicItems.length} questions: ${counts["source-backed"]} source-backed, ` +
    `${counts.computed} computed, ${counts.unverified} unverified.`;

  for (const item of topicItems) {
    const row = document.createElement("div");
    row.className = "review-row";
    const facts = (item.facts || []).join(", ");
    const link = item.source_url
      ? `<a href="${escapeHtml(item.source_url)}" target="_blank" rel="noopener">${escapeHtml(item.source_title || "open source")}</a>`
      : "";
    row.innerHTML = `
      <div class="review-main">
        <div class="review-q">${labelBadge(item)} ${escapeHtml(item.question)}</div>
        <div class="quiet small">Key: ${escapeHtml(item.answer || "(none)")}</div>
        ${facts ? `<div class="quiet small">Facts: ${escapeHtml(facts)}</div>` : ""}
        ${item.flag ? `<div class="tip small">${escapeHtml(item.flag)}</div>` : ""}
        ${item.snippet ? `<details><summary class="quiet small">${link || "show evidence"}</summary><p class="quiet small">${escapeHtml(item.snippet.slice(0, 600))}</p></details>` : link ? `<div class="small">${link}</div>` : ""}
      </div>
      <button class="ghost small-btn" type="button">Delete</button>`;
    row.querySelector("button").onclick = () => {
      reviewItems = reviewItems.filter((i) => i !== item);
      renderReview({ items: reviewItems });
    };
    list.appendChild(row);
  }
}

async function openReview() {
  const body = payload();
  const data = await fetch(`/api/quiz/${encodeURIComponent(body.topic)}`).then((r) => r.json());
  if (!data.ok) {
    $("review-msg").textContent = data.message;
    return;
  }
  renderReview(data);
  showScreen("review");
}

$("review-skip").onclick = () => showScreen("start");
$("review-start").onclick = async () => {
  const body = payload();
  const extra = $("review-paste").value
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
  for (const line of extra) {
    const parts = line.split("|").map((p) => p.trim());
    if (parts.length >= 2 && parts[0].length > 7) {
      reviewItems.push({
        question: parts[0],
        answer: parts[1],
        facts: parts[2] ? parts[2].split(",").map((f) => f.trim()).filter(Boolean) : [],
        group: "topic",
        kind: "open",
        method: "judge",
        label: "unverified",
        usable: true,
      });
    }
  }
  $("review-msg").textContent = "Saving the quiz…";
  const saved = await fetch("/api/quiz/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic: body.topic, questions: reviewItems }),
  }).then((r) => r.json());
  if (!saved.ok) {
    $("review-msg").textContent = saved.message;
    return;
  }
  $("review-msg").textContent = "";
  showScreen("start");
};

$("review-rewrite").onclick = async () => {
  const body = payload();
  $("review-msg").textContent = "Clearing the quiz…";
  await fetch(`/api/quiz/${encodeURIComponent(body.topic)}/rewrite`, { method: "POST" });
  $("review-msg").textContent = "Cleared. Start the run and a new quiz will be written.";
  showScreen("start");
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
  [/letting the student answer/i, "Letting the student answer"],
  [/writing questions|questions ·/i, "Writing questions"],
  [/scoring current|scoring the starting/i, "Scoring the starting model"],
  [/freeing|teacher loaded/i, "Freeing video memory"],
  [/compare answers|which answers|reloading the teacher/i, "Comparing student answers"],
  [/short preference|building preference|preference training|preference pairs/i, "Preference training"],
  [/scoring the preference|scoring (the )?new/i, "Scoring the new model"],
  [/training/i, "Training"],
  [/done|finished/i, "Done"],
];

function stageName(message) {
  // The old pushStage helper is gone; the timeline now comes from the stages
  // the server records, which survives a page reload.
  // A progress suffix (" · 42 of 204 answers") must not stop a stage matching,
  // or a run that reports counts would drop back to a generic "Working". The
  // suffix is stripped by its own shape, not by splitting on the separator,
  // because some real stage text contains the same separator.
  const text = String(message || "").replace(/\s*·\s*\d+ of \d+ \S+.*$/, "");
  for (const [pattern, label] of STAGE_LABELS) {
    if (pattern.test(text)) return label;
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

  // A step that reports real counts gets a real bar: the round's own share of
  // the run, scaled by how far through the step it is. Otherwise fall back to
  // the old "roughly a third of the way through a round" guess.
  const topics = Math.max(1, run.rounds || 1);
  const done = Number(run.progress_done || 0);
  const total = Number(run.progress_total || 0);
  const roundFraction = Math.min(1, (Number(run.round || 0) + 0.35) / topics);
  let fraction = roundFraction;
  let label = "";
  if (total > 0) {
    const inside = Math.max(0, Math.min(1, done / total));
    fraction = Math.min(1, ((Number(run.round || 1) - 1) + inside) / topics);
    label = `${done} of ${total} ${run.progress_label || ""}`.trim();
  }
  $("meter").style.width = `${Math.round(fraction * 100)}%`;
  const counter = $("progress-count");
  if (counter) {
    counter.textContent = label;
    counter.hidden = !label;
  }
  $("live-chart").innerHTML = scoreChart(run.history || []);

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
  $("score-after").textContent = run.no_gain || !run.kept ? "none kept" : after.toFixed(1);
  $("score-general").textContent = Number(run.general || run.general_score || 0).toFixed(0);

  if (run.no_gain) {
    $("results-msg").textContent =
      "No round beat the starting model, so the original model is the result. Nothing was kept.";
  } else if (after > before) {
    $("results-msg").textContent =
      "Kept: the score went up on a quiz the training data could not see.";
  } else {
    $("results-msg").textContent = "Not kept: it did not beat the model you started with.";
  }

  // The verified/unverified split, in plain words.
  const split = $("results-split");
  const vn = Number(run.verified_n || 0);
  const un = Number(run.unverified_n || 0);
  if (vn + un > 0) {
    const parts = [];
    if (vn) parts.push(`Verified ${Number(run.verified_score || 0).toFixed(0)} (${vn} questions)`);
    if (un) parts.push(`Unverified ${Number(run.unverified_score || 0).toFixed(0)} (${un} questions)`);
    split.textContent = parts.join(" · ") + ".";
  } else {
    split.textContent = "";
  }
  if (run.unscored) {
    split.textContent += ` ${run.unscored} item(s) could not be graded and were left out.`;
  }

  const box = $("answers");
  box.innerHTML = "";
  $("results-chart").innerHTML = scoreChart(run.history || []);
  renderSpotcheck(run);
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

// ---------------------------------------------------------------- spot check
let spotItems = [];
let spotVotes = { agree: 0, disagree: 0 };

function renderSpotcheck(run) {
  const box = $("spotcheck");
  box.innerHTML = "";
  spotVotes = { agree: 0, disagree: 0 };
  $("spotcheck-msg").textContent = "";
  const graded = (run.graded || []).filter((row) => row && row.group === "topic" && !row.unscored);
  if (!graded.length) {
    box.innerHTML = '<p class="quiet small">This run did not save graded answers.</p>';
    return;
  }
  // A steady sample, not random, so the same run always shows the same ten.
  const step = Math.max(1, Math.floor(graded.length / 10));
  spotItems = graded.filter((_, index) => index % step === 0).slice(0, 10);

  spotItems.forEach((row, index) => {
    const card = document.createElement("div");
    card.className = "answer";
    const c = row.checks || {};
    // Say how the grade was reached, not just a word. An exact check is a real
    // result: labelling a deterministic 0/10 as though the grader had failed
    // made a correct mark look like it had not been marked at all.
    const verdict =
      c.basis === "exact"
        ? (c.verdict === "checked exactly" ? "exact match" : "answer not found")
        : (c.verdict || "not graded");
    const detail = c.basis === "exact" && c.expected ? ` — key was "${c.expected}"` : "";
    card.innerHTML = `
      <h3>${escapeHtml(row.q)}</h3>
      <div class="pair"><div class="label">Key</div><div class="body ref">${escapeHtml(row.expected || "")}</div></div>
      <div class="pair"><div class="label">Facts</div><div class="body ref">${escapeHtml((row.facts || []).join(", ") || "(none)")}</div></div>
      <div class="pair"><div class="label">Student</div><div class="body">${escapeHtml((row.reply || "").slice(0, 400))}</div></div>
        <div class="pair"><div class="label">Grade</div><div class="body">${escapeHtml(verdict + detail)} · ${Number(row.points || 0).toFixed(1)}/10</div></div>
      <div class="row">
        <button class="ghost small-btn" data-vote="agree" type="button">I agree</button>
        <button class="ghost small-btn" data-vote="disagree" type="button">I disagree</button>
      </div>`;
    card.querySelectorAll("button").forEach((button) => {
      button.onclick = () => {
        if (card.dataset.voted) return;
        card.dataset.voted = "1";
        spotVotes[button.dataset.vote] += 1;
        card.querySelectorAll("button").forEach((b) => (b.disabled = true));
        updateSpotcheckMsg();
      };
    });
    box.appendChild(card);
  });
  $("spotcheck-msg").textContent = "Vote on as many as you like.";
}

function updateSpotcheckMsg() {
  const total = spotVotes.agree + spotVotes.disagree;
  if (!total) return;
  $("spotcheck-msg").textContent =
    `You agreed with ${spotVotes.agree} of ${total} grade${total === 1 ? "" : "s"} you checked.`;
  // Save the vote on the run record so it is not lost.
  if (currentRun && currentRun.id) {
    fetch(`/api/runs/${currentRun.id}/spotcheck`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spotVotes),
    }).catch(() => {});
  }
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
  loadModelTree();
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

async function loadModelTree() {
  const box = $("model-tree");
  box.innerHTML = "";
  let data;
  try {
    data = await fetch("/api/my-models").then((r) => r.json());
  } catch {
    box.innerHTML = '<p class="quiet">Could not read My Models.</p>';
    return;
  }
  const rows = data.tree || [];
  if (!rows.length) {
    box.innerHTML =
      '<p class="quiet">No saved models yet. A model appears here the first time a round is kept.</p>';
    return;
  }
  for (const row of rows) {
    const item = document.createElement("div");
    item.className = "tree-row";
    item.style.paddingLeft = `${row.depth * 22}px`;
    item.innerHTML = `
      <span class="tree-name">${row.depth ? "↳ " : ""}${escapeHtml(row.name)}</span>
      <span class="quiet small">${escapeHtml((row.topics || []).join(" · "))}</span>`;
    box.appendChild(item);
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
async function loadPrices() {
  const data = await fetch("/api/prices").then((r) => r.json());
  $("prices-checked").textContent = `Prices checked on ${data.checked_on}.`;
  const links = (data.sources || [])
    .map((s) => `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(s.name)}</a>`)
    .join(" · ");
  $("price-sources").innerHTML = links ? `Official pages: ${links}` : "";
  $("price-disclaimer").textContent = data.disclaimer || "";
  renderPriceList(data.price_table || {});
}

$("gear").onclick = async () => {
  const data = await fetch("/api/settings").then((r) => r.json());
  showVersion(data.version);
  $("set-url").value = data.teacher_url;
  $("set-model").value = data.teacher_model;
  $("set-key").value = "";
  fillStudentPicker($("set-student"), data.students, data.student);
  $("set-student-note").textContent =
    "This only sets which student is picked by default; the run screen still lets you change it.";
  renderPriceList(data.price_table || {});
  $("set-price-name").value = "";
  $("set-price-in").value = "";
  $("set-price-out").value = "";
  $("price-msg").textContent = "";
  const sources = data.fact_sources || {};
  $("set-sources").value = sources.mode || "wikipedia";
  $("set-sites").value = (sources.sites || []).join("\n");
  $("set-notes").value = sources.notes_folder || "";
  const grader = data.grader || {};
  $("set-grader").value = grader.mode || "same";
  $("set-grader-url").value = grader.url || "";
  $("set-grader-model").value = grader.model || "";
  $("set-grader-key").value = "";
  $("grader-box").hidden = (grader.mode || "same") !== "separate";
  $("settings-msg").textContent = "";
  $("settings").showModal();
  loadPrices();
  loadDisk();
  loadDisk();
};

function fillStudentPicker(select, students, current) {
  select.innerHTML = "";
  for (const name of students || []) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    if (name === current) option.selected = true;
    select.appendChild(option);
  }
}

function renderPriceList(table) {
  const box = $("price-list");
  box.innerHTML = "";
  const names = Object.keys(table || {}).filter((name) => name !== "local").sort();
  if (!names.length) {
    box.innerHTML = '<p class="quiet small">No prices saved yet.</p>';
    return;
  }
  for (const name of names) {
    const row = table[name] || {};
    const item = document.createElement("div");
    item.className = "price-row";
    item.innerHTML = `
      <span class="price-name">${escapeHtml(name)}</span>
      <span class="quiet small">in $${Number(row.prompt || 0).toFixed(2)} · out $${Number(row.completion || 0).toFixed(2)} per 1M</span>
      <button class="ghost small-btn" type="button">Edit</button>`;
    item.querySelector("button").onclick = () => {
      $("set-price-name").value = name;
      $("set-price-in").value = Number(row.prompt || 0);
      $("set-price-out").value = Number(row.completion || 0);
      $("price-msg").textContent = `Editing ${name}. Change the numbers and press Save this price.`;
    };
    box.appendChild(item);
  }
}

$("add-price").onclick = async () => {
  const name = $("set-price-name").value.trim();
  const promptPrice = Number($("set-price-in").value);
  const answerPrice = Number($("set-price-out").value);
  const msg = $("price-msg");
  if (!name) {
    msg.textContent = "Type the model name exactly as the teacher reports it.";
    $("set-price-name").focus();
    return;
  }
  if (!Number.isFinite(promptPrice) || !Number.isFinite(answerPrice) || promptPrice < 0 || answerPrice < 0) {
    msg.textContent = "Enter a number for both input and output, zero or more.";
    return;
  }
  if (promptPrice === 0 && answerPrice === 0) {
    msg.textContent =
      "Both prices are zero. That makes this model look free; if it is a cloud teacher, enter its real prices.";
    return;
  }
  msg.textContent = "Saving…";
  const data = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ price_table: { [name]: { prompt: promptPrice, completion: answerPrice } } }),
  }).then((r) => r.json());
  if (!data.ok) {
    msg.textContent = data.message;
    return;
  }
  renderPriceList(data.settings.price_table || {});
  msg.textContent =
    `Saved ${name}: $${promptPrice.toFixed(2)} in and $${answerPrice.toFixed(2)} out per 1M tokens. ` +
    `One million in and one million out now costs $${(promptPrice + answerPrice).toFixed(2)}.`;
};

$("remove-price").onclick = async () => {
  const name = $("set-price-name").value.trim();
  const msg = $("price-msg");
  if (!name) {
    msg.textContent = "Type the model name you want to remove.";
    return;
  }
  const data = await fetch("/api/settings/price/remove", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  }).then((r) => r.json());
  if (!data.ok) {
    msg.textContent = data.message;
    return;
  }
  renderPriceList(data.settings.price_table || {});
  msg.textContent = `Removed the price for ${name}.`;
};

$("set-grader").onchange = () => {
  $("grader-box").hidden = $("set-grader").value !== "separate";
};

async function loadDisk() {
  const msg = $("disk-msg");
  try {
    const data = await fetch("/api/disk").then((r) => r.json());
    msg.textContent =
      `DistillStudio data uses ${data.data_gb} GB (exports ${data.exports_gb} GB, of which ` +
      `${data.merged_gb} GB is throwaway merged copies; adapters ${data.adapters_gb} GB). ` +
      `${data.free_gb} GB free on this drive.`;
  } catch {
    msg.textContent = "Could not read disk usage.";
  }
}

$("cleanup").onclick = async () => {
  const msg = $("disk-msg");
  msg.textContent = "Removing merged working copies…";
  const data = await fetch("/api/disk/cleanup", { method: "POST" }).then((r) => r.json());
  msg.textContent = data.message;
};

$("save-settings").onclick = async () => {
  const msg = $("settings-msg");
  msg.textContent = "Saving…";
  const data = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      teacher_url: $("set-url").value.trim(),
      teacher_model: $("set-model").value.trim(),
      api_key: $("set-key").value,
      student: $("set-student").value,
      fact_sources: {
        mode: $("set-sources").value,
        wikipedia: $("set-sources").value !== "off",
        sites: $("set-sites").value.split("\n").map((s) => s.trim()).filter(Boolean),
        notes_folder: $("set-notes").value.trim(),
      },
      grader: {
        mode: $("set-grader").value,
        url: $("set-grader-url").value.trim(),
        model: $("set-grader-model").value.trim(),
        api_key: $("set-grader-key").value || undefined,
      },
    }),
  }).then((r) => r.json());
  msg.textContent = data.ok ? "Saved on this PC." : data.message;
};

// ---------------------------------------------------------------- run bar
// A strip under the header that is present on every screen while a run exists,
// so a run in progress is never invisible and Start is never a surprise.
function renderRunBar(run) {
  const bar = $("runbar");
  if (!bar) return;
  if (!run) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;

  const status = run.status || "";
  const paused = Boolean(run.paused);
  const live = status === "running" || status === "queued";
  const percent = Math.max(0, Math.min(100, Number(run.percent || 0)));

  const dot = $("runbar-dot");
  dot.className = "runbar-dot";
  if (paused) dot.classList.add("paused");
  else if (!live) dot.classList.add("stopped");

  $("runbar-topic").textContent = run.topic || "Run";
  // Say what it is doing, and never leave a live run with a blank line.
  const where = run.round ? `Round ${run.round}/${run.rounds || 1}` : "";
  let msg = run.message || "";
  if (paused) msg = "Paused";
  else if (status === "done") msg = "Finished";
  else if (status === "stopped") msg = "Stopped";
  else if (status === "failed") msg = "Failed";
  $("runbar-msg").textContent = [where, msg].filter(Boolean).join(" · ");

  $("runbar-meter").style.width = `${percent}%`;
  $("runbar-pct").textContent = `${percent}%`;
  $("runbar-spent").textContent =
    run.spent_usd != null ? money(run.spent_usd) : "";

  // Controls only mean something while it is actually going.
  const pause = $("runbar-pause");
  const stop = $("runbar-stop");
  pause.hidden = !live;
  stop.hidden = !live;
  pause.textContent = paused ? "Resume" : "Pause";
  pause.title = paused
    ? "Carry on from exactly where it stopped"
    : "Hold the run where it is; it keeps its place";
  pause.disabled = false;
  stop.disabled = false;
}

$("runbar-open").onclick = () => {
  const run = currentRun;
  if (!run) return;
  // Finished runs open their results; anything else opens the live screen.
  if (run.status === "done") {
    renderResults(run);
  } else if (run.status === "review") {
    openReview();
  } else {
    showScreen("progress");
    renderProgress(run);
  }
};

$("runbar-pause").onclick = async () => {
  const paused = Boolean(currentRun && currentRun.paused);
  const path = paused ? "/api/runs/resume" : "/api/runs/pause";
  const button = $("runbar-pause");
  button.disabled = true;
  try {
    const data = await fetch(path, { method: "POST" }).then((r) => r.json());
    if (!data.ok) {
      // Nothing running any more; stop pretending otherwise.
      button.hidden = true;
      $("progress-msg").textContent = data.message || "";
      return;
    }
    // The next event tick brings the real state; this just feels instant.
    if (currentRun) currentRun.paused = !paused;
    renderRunBar(currentRun);
  } finally {
    button.disabled = false;
  }
};

$("runbar-stop").onclick = async () => {
  const button = $("runbar-stop");
  button.disabled = true;
  button.textContent = "Stopping…";
  try {
    const data = await fetch("/api/runs/stop", { method: "POST" }).then((r) => r.json());
    if (!data.ok) {
      button.textContent = "Abort";
      $("runbar-msg").textContent = data.message || "";
      return;
    }
    $("runbar-msg").textContent = data.message || "Stopping…";
    const stop = $("stop");
    if (stop) stop.disabled = true;
    const pm = $("progress-msg");
    if (pm) pm.textContent = data.message || "";
  } finally {
    button.textContent = "Abort";
    button.disabled = false;
  }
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
  if (data.split) renderVram(data.split, gpu.vram_used, gpu.vram_total);

  const run = data.run;
  if (!run) return;
  currentRun = run;
  renderRunBar(run);
  const onProgress = !$("screen-progress").hidden;
  const onReview = !$("screen-review").hidden;
  const onResults = !$("screen-results").hidden;
  if (onProgress) {
    if (run.status === "running" || run.status === "queued") {
      renderProgress(run);
    } else if (run.status === "review") {
      // The quiz is ready. Show it once, then stop re-opening it.
      const progress = $("screen-progress");
      if (!progress.dataset.reviewed) {
        progress.dataset.reviewed = "1";
        openReview();
      }
    } else if (run.status === "done") {
      $("stop").disabled = true;
      renderResults(run);
    } else if (run.status === "failed" || run.status === "stopped") {
      $("stop").disabled = true;
      $("progress-msg").textContent =
        `Stopped: ${run.error || run.message || "the run could not finish."}`;
    }
  } else if ((onReview || onResults) && run.status === "done" && !run._rendered) {
    // A run that finished while this page was elsewhere still gets shown.
    renderResults(run);
  }
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function renderVram(split, gpuUsed, gpuTotal) {
  if (!split) return;
  const total = Number(split.total_gb || gpuTotal || 0);
  if (total <= 0) return;
  const student = Number(split.student_gb || 0);
  const teacher = Number(split.teacher_gb || 0);
  const used = Number(split.device_used_gb || gpuUsed || 0);
  const other = Math.max(0, Number(split.other_gb || used - student - teacher));
  const free = Math.max(0, total - used);
  const pct = (value) => `${Math.max(0, Math.min(100, (value / total) * 100)).toFixed(1)}%`;

  $("vram-student").style.width = pct(student);
  $("vram-teacher").style.width = pct(teacher);
  $("vram-other").style.width = pct(other);
  $("vram-other-gb").textContent = `${other.toFixed(2)} GB`;
  $("vram-free-gb").textContent = `${free.toFixed(2)} GB`;
  $("vram-total").textContent = `${used.toFixed(2)} of ${total.toFixed(2)} GB in use`;

  const note = $("vram-note");
  const studentLabel = split.student_active ? "on the card now" : "at rest";
  const teacherLabel = split.teacher_active ? "on the card now" : "at rest";
  $("vram-student-gb").textContent = `${student.toFixed(2)} GB · ${studentLabel}`;
  $("vram-teacher-gb").textContent = `${teacher.toFixed(2)} GB · ${teacherLabel}`;

  // A cloud teacher is never on this card. A model left open in LM Studio is
  // real memory use, but it belongs to something else, so say that plainly
  // instead of labelling it "Teacher" and confusing whoever is watching.
  if (split.teacher_is_local === false) {
    const idle = Number(split.idle_lmstudio_gb || 0);
    $("vram-teacher").style.width = pct(idle);
    $("vram-other").style.width = pct(Math.max(0, other - idle));
    // The grey segment must not claim the idle model's bytes as Windows use.
    $("vram-other-gb").textContent = `${Math.max(0, other - idle).toFixed(2)} GB`;
    $("vram-teacher-gb").textContent = idle > 0 ? `${idle.toFixed(2)} GB · idle in LM Studio` : "none · cloud teacher";
    note.textContent =
      idle > 0
        ? `This run's teacher is a cloud API, so it never uses your card. The ${idle.toFixed(2)} GB marked "idle in LM Studio" is a model left loaded from something else — unload it in LM Studio if you want the memory back.`
        : "This run's teacher is a cloud API, so it never uses your card. Everything shown is Windows, the student while it runs, and your other apps.";
    return;
  }

  if (student > 0 && teacher > 0) {
    note.textContent =
      "Windows does not report per-program video memory, so each side is measured while it is loaded. " +
      `Student ${studentLabel}; teacher ${teacherLabel}. They take turns, so they are never on the card at the same time.`;
  } else if (split.teacher_active || teacher > 0) {
    note.textContent =
      "The teacher is the one on the card right now. It is unloaded before training so the student has the room to itself.";
  } else if (split.student_active || student > 0) {
    note.textContent =
      "The student is the one on the card right now. The teacher is unloaded while this happens.";
  } else {
    // Neither side is loaded, so every byte shown is other software. Saying
    // "nothing from DistillStudio is on the card" next to a 4 GB figure reads as
    // if the app were holding it, which is exactly the wrong conclusion.
    note.textContent =
      other > 0.2
        ? `Nothing from DistillStudio is loaded right now. The ${other.toFixed(2)} GB in use is Windows and your other apps (desktop, browser, overlay), not this app.`
        : "Nothing from DistillStudio is loaded right now, and the card is essentially empty.";
  }
}

// ---------------------------------------------------------------- score chart
// A tiny SVG line chart. No chart library, because the app has to install
// cleanly on a fresh Windows machine and every dependency is a risk.
function scoreChart(history, width = 640, height = 180) {
  const rows = (history || []).filter((row) => row && row.score != null);
  if (!rows.length) return "";
  const pad = { top: 18, right: 18, bottom: 26, left: 34 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const values = rows.flatMap((row) => [Number(row.before ?? 0), Number(row.score ?? 0)]);
  const max = Math.max(100, ...values);
  const min = 0;
  const x = (i) => pad.left + (rows.length === 1 ? innerW / 2 : (innerW * i) / (rows.length - 1));
  const y = (v) => pad.top + innerH - ((Number(v) - min) / Math.max(1, max - min)) * innerH;

  const beforePts = rows.map((row, i) => `${x(i)},${y(row.before ?? 0)}`).join(" ");
  const afterPts = rows.map((row, i) => `${x(i)},${y(row.score ?? 0)}`).join(" ");
  const dots = rows
    .map(
      (row, i) =>
        `<circle cx="${x(i)}" cy="${y(row.score ?? 0)}" r="3.5" fill="${row.kept ? "#8be0c2" : "#f87171"}" />`
    )
    .join("");
  const labels = rows
    .map(
      (row, i) =>
        `<text x="${x(i)}" y="${height - 8}" fill="#93a1b3" font-size="11" text-anchor="middle">R${row.round ?? i + 1}</text>`
    )
    .join("");

  return `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Score by round">
    <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${height - pad.bottom}" stroke="#27323f" />
    <line x1="${pad.left}" y1="${height - pad.bottom}" x2="${width - pad.right}" y2="${height - pad.bottom}" stroke="#27323f" />
    <text x="4" y="${pad.top + 4}" fill="#93a1b3" font-size="11">${max}</text>
    <text x="10" y="${height - pad.bottom}" fill="#93a1b3" font-size="11">0</text>
    <polyline points="${beforePts}" fill="none" stroke="#93a1b3" stroke-width="2" stroke-dasharray="5 4" />
    <polyline points="${afterPts}" fill="none" stroke="#6aa9ff" stroke-width="2.5" />
    ${dots}${labels}
  </svg>`;
}

// ---------------------------------------------------------------- boot
loadSettings();
showScreen("topic");
// Ask once straight away so a run already in progress is visible immediately,
// instead of appearing a second later when the first event arrives.
fetch("/api/runs/current")
  .then((r) => r.json())
  .then((data) => {
    if (data && data.run) {
      currentRun = data.run;
      renderRunBar(data.run);
    }
  })
  .catch(() => {
    // The event stream will fill the bar in when it connects.
  });
