"use strict";
// Everything that comes from the server is written with textContent, never as HTML: the data is sent by programs
// that nobody has checked (see the content security policy of the page).

function cell(row, tag, text) {
  const c = document.createElement(tag);
  c.textContent = String(text);
  row.appendChild(c);
  return c;
}

function fill(table, rows) {
  const body = table.tBodies[0];
  body.replaceChildren();
  for (const values of rows) {
    const tr = body.insertRow();
    for (const v of values) cell(tr, "td", v);
  }
}

function variantOf(card) {
  const models = card && card.validation && card.validation.models;
  const name = card && card.variant ? card.variant : "fp32";
  return models && models[name] ? models[name] : null;
}

function showModels(models) {
  fill(
    document.getElementById("models"),
    models.map((m) => {
      const v = variantOf(m.card);
      const f1 = v && typeof v.macro_f1 === "number" ? v.macro_f1.toFixed(3) : "-";
      return [m.version, (m.size_bytes / 1024).toFixed(0) + " KB", f1, m.created_at];
    }),
  );
}

// A valid matrix is square, has one row per class, and holds whole numbers that are not negative.
function validMatrix(cm, classes) {
  return (
    Array.isArray(cm) &&
    Array.isArray(classes) &&
    cm.length === classes.length &&
    cm.every((r) => Array.isArray(r) && r.length === classes.length && r.every((n) => Number.isInteger(n) && n >= 0))
  );
}

function showMatrix(model) {
  const table = document.getElementById("matrix");
  const note = document.getElementById("matrix-note");
  table.replaceChildren();
  const v = variantOf(model && model.card);
  const classes = model && model.card && model.card.classes;
  if (!model) {
    note.textContent = "No model is registered yet.";
    return;
  }
  if (!v || !validMatrix(v.confusion, classes)) {
    note.textContent = "This card has no confusion matrix.";
    return;
  }
  note.textContent = "Rows are the true class, columns the predicted class. Shade: share of the row.";
  const head = table.insertRow();
  cell(head, "th", "true \\ predicted").className = "corner";
  for (const name of classes) cell(head, "th", name);
  v.confusion.forEach((counts, i) => {
    const tr = table.insertRow();
    cell(tr, "th", classes[i]).className = "corner";
    const total = counts.reduce((a, b) => a + b, 0);
    counts.forEach((n) => {
      const td = cell(tr, "td", n);
      const share = total > 0 ? n / total : 0;
      td.style.backgroundColor = "rgba(30, 90, 200, " + (share * 0.85).toFixed(2) + ")";
      td.style.color = share > 0.5 ? "#fff" : "#1b1b1f";
    });
  });
}

function showMetrics(summary) {
  fill(
    document.getElementById("totals"),
    summary.totals.map((t) => [t.model_version, t.batches, t.windows, t.fires]),
  );
  const labels = summary.batches.map((b) => b.received_at.replace("T", " ").replace("+00:00", " UTC"));
  new Chart(document.getElementById("latency"), {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        { label: "median (ms)", data: summary.batches.map((b) => b.latency_p50_ms), borderColor: "#1e5ac8", tension: 0.2 },
        { label: "95th percentile (ms)", data: summary.batches.map((b) => b.latency_p95_ms), borderColor: "#c85a1e", tension: 0.2 },
      ],
    },
    options: { animation: false, responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true } } },
  });
}

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + " answered " + response.status);
  return response.json();
}

// Each part of the page loads on its own, so one failed request does not blank the others.
async function main() {
  const status = document.getElementById("status");
  const problems = [];
  let models = [];
  let batches = 0;
  try {
    models = await getJson("/api/models");
    showModels(models);
    const select = document.getElementById("version");
    for (const m of models) select.add(new Option(m.version, m.version));
    select.addEventListener("change", () => showMatrix(models.find((m) => m.version === select.value)));
    showMatrix(models[0]);
  } catch (e) {
    problems.push("models: " + e.message);
  }
  try {
    const summary = await getJson("/api/metrics/summary");
    batches = summary.batches.length;
    showMetrics(summary);
  } catch (e) {
    problems.push("metrics: " + e.message);
  }
  if (problems.length > 0) {
    status.textContent = "Could not load everything. " + problems.join("; ");
    status.className = "error";
  } else {
    status.textContent = models.length + " model version(s), " + batches + " metrics batch(es). Reload to refresh.";
  }
}

main();
