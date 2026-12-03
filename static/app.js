"use strict";
const $ = (id) => document.getElementById(id);
let projects = {};
let current = null;
let models = [];
let histories = {};

async function api(method, url, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(url, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.error || "Erreur");
  return data;
}

let statusTimer = null;
function status(msg, kind) {
  const el = $("status");
  el.textContent = msg;
  el.className = "status " + kind;
  el.hidden = !msg;
  clearTimeout(statusTimer);
  if (msg && kind === "ok") statusTimer = setTimeout(() => { el.hidden = true; }, 5000);
}

async function guard(btn, fn) {
  btn.disabled = true;
  btn.classList.add("busy");
  try { await fn(); } catch (e) { status(e.message, "err"); } finally {
    btn.disabled = false;
    btn.classList.remove("busy");
  }
}

function showTab(name) {
  for (const t of document.querySelectorAll(".tab")) {
    const on = t.dataset.tab === name;
    t.classList.toggle("active", on);
    t.setAttribute("aria-selected", on);
  }
  for (const p of document.querySelectorAll(".panel")) p.hidden = p.dataset.panel !== name;
  if (name === "test") $("chatInput").focus();
}
for (const t of document.querySelectorAll(".tab")) t.onclick = () => showTab(t.dataset.tab);

function showEditor(on) {
  $("editor").hidden = !on;
  $("empty").hidden = on;
}

function renderProjects() {
  const ul = $("projects");
  ul.replaceChildren();
  const names = Object.keys(projects).sort();
  $("noProject").hidden = names.length > 0;
  for (const name of names) {
    const li = document.createElement("li");
    li.className = name === current ? "active" : "";
    li.tabIndex = 0;
    const label = document.createElement("span");
    label.className = "name";
    label.textContent = name;
    li.append(label);
    const tags = document.createElement("span");
    if (projects[name].trained) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = "entraîné";
      tags.append(tag);
    }
    if (projects[name].lora_model) {
      const tag = document.createElement("span");
      tag.className = "tag lora";
      tag.textContent = "LoRA";
      tags.append(tag);
    }
    li.append(tags);
    li.onclick = () => select(name);
    li.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(name); } };
    ul.append(li);
  }
}

function renderBaseSelect(value) {
  const sel = $("base");
  sel.replaceChildren();
  const names = models.includes(value) || !value ? models : [value, ...models];
  for (const m of names) sel.append(new Option(m, m));
  if (value) sel.value = value;
}

function exampleRow(ex) {
  const div = document.createElement("div");
  div.className = "example";
  const q = document.createElement("textarea");
  q.rows = 2; q.placeholder = "Question / entrée utilisateur"; q.value = ex.user || "";
  const a = document.createElement("textarea");
  a.rows = 3; a.placeholder = "Réponse attendue"; a.value = ex.assistant || "";
  const head = document.createElement("div");
  head.className = "head";
  const num = document.createElement("span");
  const del = document.createElement("button");
  del.className = "danger"; del.textContent = "Retirer";
  del.onclick = () => { div.remove(); updateCount(); };
  head.append(num, del);
  div.append(head, q, a);
  return div;
}

function updateCount() {
  const rows = [...$("examples").children];
  $("count").textContent = rows.length;
  $("noExample").hidden = rows.length > 0;
  rows.forEach((r, i) => { r.querySelector(".head span").textContent = "Exemple " + (i + 1); });
}

function select(name) {
  current = name;
  const p = projects[name];
  showEditor(true);
  showTab("config");
  $("title").textContent = name;
  renderBaseSelect(p.base_model);
  $("system").value = p.system || "";
  $("temperature").value = p.parameters.temperature;
  $("top_p").value = p.parameters.top_p;
  $("num_ctx").value = p.parameters.num_ctx;
  $("examples").replaceChildren(...p.examples.map(exampleRow));
  $("exportLink").href = "/api/projects/" + encodeURIComponent(name) + "/export";
  histories = {};
  $("chat").replaceChildren();
  fillChatModel(true);
  ftWasRunning = false;
  $("ftLog").hidden = true;
  pollFinetune();
  updateCount();
  renderProjects();
}

function collect() {
  const examples = [...$("examples").children].map((d) => {
    const [q, a] = d.querySelectorAll("textarea");
    return { user: q.value, assistant: a.value };
  });
  return {
    base_model: $("base").value,
    system: $("system").value,
    parameters: {
      temperature: $("temperature").value,
      top_p: $("top_p").value,
      num_ctx: $("num_ctx").value,
    },
    examples,
  };
}

async function save() {
  projects[current] = await api("PUT", "/api/projects/" + encodeURIComponent(current), collect());
  renderProjects();
}

async function refreshModels() {
  try {
    models = await api("GET", "/api/models");
    status(models.length ? "" : "Aucun modèle Ollama installé. Lancez par ex. : ollama pull llama3.2", models.length ? "ok" : "info");
  } catch (e) { models = []; status(e.message, "err"); }
  fillChatModel();
}

function addMsg(role, text) {
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.textContent = text;
  $("chat").append(div);
  $("chat").scrollTop = $("chat").scrollHeight;
}

// Ctrl+S : enregistrer le projet ouvert
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s" && current) {
    e.preventDefault();
    $("save").click();
  }
});

$("newName").onkeydown = (e) => { if (e.key === "Enter") $("addProject").click(); };
$("addProject").onclick = () => guard($("addProject"), async () => {
  const name = $("newName").value.trim().toLowerCase();
  if (!name) throw new Error("Saisissez un nom de projet");
  if (projects[name]) throw new Error("Ce projet existe déjà");
  if (!models.length) await refreshModels();
  if (!models.length) throw new Error("Aucun modèle de base disponible");
  projects[name] = await api("PUT", "/api/projects/" + encodeURIComponent(name), {
    base_model: models[0], system: "", examples: [],
    parameters: { temperature: 0.7, top_p: 0.9, num_ctx: 4096 },
  });
  $("newName").value = "";
  select(name);
  status("Projet créé", "ok");
});

$("addExample").onclick = () => {
  const row = exampleRow({});
  $("examples").append(row);
  updateCount();
  row.querySelector("textarea").focus();
};

$("save").onclick = () => guard($("save"), async () => { await save(); status("Enregistré", "ok"); });

$("train").onclick = () => guard($("train"), async () => {
  await save();
  status("Entraînement en cours…", "info");
  await api("POST", "/api/projects/" + encodeURIComponent(current) + "/train");
  projects[current].trained = true;
  renderProjects();
  await refreshModels();
  $("chatModel").value = current;
  histories = {};
  $("chat").replaceChildren();
  status("Modèle « " + current + " » créé. Testez-le dans le chat ci-dessous ou avec : ollama run " + current, "ok");
});

$("remove").onclick = () => guard($("remove"), async () => {
  if (!confirm("Supprimer le projet « " + current + " » ?")) return;
  const wasTrained = projects[current].trained;
  await api("DELETE", "/api/projects/" + encodeURIComponent(current));
  if (wasTrained && confirm("Supprimer aussi le modèle Ollama « " + current + " » ?")) {
    await api("DELETE", "/api/models/" + encodeURIComponent(current)).catch(() => {});
  }
  delete projects[current];
  current = null;
  showEditor(false);
  renderProjects();
  await refreshModels();
  status("Projet supprimé", "ok");
});

$("importBtn").onclick = () => $("importFile").click();
$("importFile").onchange = async (ev) => {
  const file = ev.target.files[0];
  ev.target.value = "";
  if (!file) return;
  try {
    const rows = [];
    for (const line of (await file.text()).split("\n")) {
      if (!line.trim()) continue;
      const msgs = JSON.parse(line).messages || [];
      const u = msgs.find((m) => m.role === "user");
      const a = msgs.find((m) => m.role === "assistant");
      if (u && a) rows.push({ user: u.content, assistant: a.content });
    }
    for (const r of rows) $("examples").append(exampleRow(r));
    updateCount();
    status(rows.length + " exemple(s) importé(s)", "ok");
  } catch { status("Fichier JSONL invalide (format : {\"messages\":[{role,content},…]})", "err"); }
};

function fillChatModel(reset) {
  const sel = $("chatModel");
  const previous = sel.value;
  sel.replaceChildren(...models.map((m) => new Option(m, m)));
  const p = projects[current];
  if (!reset && models.includes(previous)) sel.value = previous;
  else if (models.includes(current)) sel.value = current;
  else if (p && models.includes(p.base_model)) sel.value = p.base_model;
}

// Envoie la conversation d'un modèle et affiche la réponse au fil de l'eau.
async function streamReply(model, label) {
  const hist = (histories[model] = histories[model] || []);
  const div = document.createElement("div");
  div.className = "msg assistant pending";
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = label;
  const body = document.createElement("span");
  body.className = "body";
  div.append(who, body);
  $("chat").append(div);

  const resp = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, messages: hist }),
  }).catch(() => null);
  if (!resp || !resp.ok) {
    const err = resp ? await resp.json().catch(() => ({})) : {};
    div.remove();
    throw new Error(err.error || "Serveur injoignable");
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let text = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    text += decoder.decode(value, { stream: true });
    body.textContent = text;
    $("chat").scrollTop = $("chat").scrollHeight;
  }
  div.classList.remove("pending");
  hist.push({ role: "assistant", content: text });
}

// ---------- fine-tuning LoRA ----------
let ftWasRunning = false;

async function pollFinetune() {
  if (!current) return;
  let s;
  try { s = await api("GET", "/api/finetune/status"); } catch { return; }
  const mine = s.project === current;
  const ready = !!s.gpu && s.unsloth;
  $("ftStart").disabled = !ready || s.running;
  $("ftStop").hidden = !(s.running && mine);
  if (!s.gpu) $("ftInfo").textContent = "Aucun GPU utilisable détecté (PyTorch avec CUDA ou ROCm requis) : le fine-tuning Unsloth est indisponible.";
  else if (!s.unsloth) $("ftInfo").textContent = "GPU détecté (" + s.gpu + ") mais Unsloth n'est pas installé : pip install -r requirements-finetune.txt";
  else if (s.running && !mine) $("ftInfo").textContent = "Un fine-tuning est en cours pour le projet « " + s.project + " ».";
  else {
    const lora = projects[current] && projects[current].lora_model;
    $("ftInfo").textContent = "GPU : " + s.gpu + (lora ? " — modèle fine-tuné disponible : " + lora : "");
  }
  const showLog = mine && !!s.log;
  $("ftLog").hidden = !showLog;
  if (showLog) {
    const log = $("ftLog");
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
    log.textContent = s.log;
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
  if (ftWasRunning && !s.running && mine) {
    if (s.returncode === 0) {
      projects = await api("GET", "/api/projects");
      renderProjects();
      await refreshModels();
      const lora = projects[current] && projects[current].lora_model;
      if (lora) $("chatModel").value = lora;
      status("Fine-tuning terminé. Modèle « " + lora + " » prêt à être testé.", "ok");
    } else if (s.returncode !== null) {
      status("Le fine-tuning a échoué ou a été arrêté (voir le journal).", "err");
    }
  }
  ftWasRunning = s.running && mine;
}

$("ftStart").onclick = () => guard($("ftStart"), async () => {
  await save();
  await api("POST", "/api/projects/" + encodeURIComponent(current) + "/finetune", {
    hf_model: $("ftHf").value.trim(),
    epochs: $("ftEpochs").value,
    rank: $("ftRank").value,
    learning_rate: $("ftLr").value,
    max_seq_length: $("ftSeq").value,
  });
  status("Fine-tuning lancé : cela peut prendre plusieurs minutes.", "info");
  ftWasRunning = true;
  await pollFinetune();
});
$("ftStop").onclick = () => guard($("ftStop"), async () => {
  await api("POST", "/api/finetune/stop");
  status("Arrêt demandé…", "info");
});
setInterval(pollFinetune, 3000);

$("send").onclick = () => guard($("send"), async () => {
  const text = $("chatInput").value.trim();
  if (!text) return;
  const model = $("chatModel").value;
  if (!model) throw new Error("Aucun modèle à tester");
  const targets = [model];
  const base = projects[current].base_model;
  if ($("compare").checked && base !== model) targets.push(base);
  $("chatInput").value = "";
  addMsg("user", text);
  for (const m of targets) (histories[m] = histories[m] || []).push({ role: "user", content: text });
  const results = await Promise.allSettled(
    targets.map((m) => streamReply(m, m === model ? m + (m === current ? " (entraîné)" : "") : m + " (base)")));
  for (const [i, r] of results.entries()) {
    if (r.status === "rejected") {
      histories[targets[i]].pop();  // retire la question sans réponse
      status(targets[i] + " : " + r.reason.message, "err");
    }
  }
});
$("chatInput").onkeydown = (e) => { if (e.key === "Enter" && !$("send").disabled) $("send").click(); };
$("reset").onclick = () => { histories = {}; $("chat").replaceChildren(); $("chatInput").focus(); };

(async () => {
  await refreshModels();
  try { projects = await api("GET", "/api/projects"); } catch (e) { status(e.message, "err"); }
  renderProjects();
})();
