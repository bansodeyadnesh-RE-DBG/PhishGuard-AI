const statusPill = document.getElementById("api-status");
const errorBox = document.getElementById("error-box");

const resultCard = document.getElementById("result-card");
const batchResultCard = document.getElementById("batch-result-card");

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function riskColor(score) {
  if (score >= 80) return "#ef4444";
  if (score >= 52) return "#f97316";
  if (score >= 25) return "#f59e0b";
  return "#22c55e";
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = String(str);
  return div.innerHTML;
}

// Tab switching
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    clearError();
  });
});

// Sample URL chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("url-input").value = chip.dataset.url;
    document.getElementById("single-form").requestSubmit();
  });
});

async function loadHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (res.ok && data.model_loaded) {
      statusPill.textContent = `Model Ready (${data.model_name})`;
      statusPill.className = "status-pill ok";
    } else {
      statusPill.textContent = "Model Unavailable";
      statusPill.className = "status-pill err";
    }
  } catch {
    statusPill.textContent = "API Offline";
    statusPill.className = "status-pill err";
  }
}

async function loadHistory() {
  try {
    const res = await fetch("/history?limit=15");
    if (!res.ok) return;
    const data = await res.json();

    document.getElementById("stat-total").textContent = `Total: ${data.total_scans}`;
    document.getElementById("stat-phish").textContent = `Phishing: ${data.phishing_scans}`;
    document.getElementById("stat-legit").textContent = `Legitimate: ${data.legitimate_scans}`;

    const tbody = document.getElementById("history-tbody");
    if (!data.recent.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="muted">No scans yet.</td></tr>';
      return;
    }

    tbody.innerHTML = data.recent
      .map((item) => {
        const dt = item.created_at.replace("T", " ").slice(0, 19);
        return `
          <tr>
            <td class="url-cell">${escapeHtml(item.url)}</td>
            <td><span class="badge ${item.verdict}">${item.verdict.toUpperCase()}</span></td>
            <td><strong>${item.risk_score}</strong> / 100 (${item.risk_level})</td>
            <td class="muted">${dt}</td>
          </tr>
        `;
      })
      .join("");
  } catch {
    // Silent fail on initial load
  }
}

function renderSingleResult(data) {
  resultCard.classList.remove("hidden");
  const badge = document.getElementById("verdict-badge");
  badge.textContent = data.verdict.toUpperCase();
  badge.className = `badge ${data.verdict}`;

  document.getElementById("result-url").textContent = data.url;
  document.getElementById("risk-score").textContent = data.risk_score;
  document.getElementById("risk-level").textContent = `${data.risk_level} RISK`;

  const meter = document.getElementById("risk-meter");
  meter.style.width = `${data.risk_score}%`;
  meter.style.background = riskColor(data.risk_score);

  document.getElementById("result-prob").textContent = `${(data.phishing_probability * 100).toFixed(2)}%`;
  document.getElementById("result-thresh").textContent = data.threshold_used;
  document.getElementById("result-latency").textContent = `${data.latency_ms} ms`;

  const list = document.getElementById("explanations-list");
  list.innerHTML = data.explanations
    .map(
      (s) => `
      <li class="signal-item ${s.severity}">
        <strong>[${s.severity.toUpperCase()}]</strong> ${escapeHtml(s.reason)}
      </li>
    `
    )
    .join("");
}

document.getElementById("single-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError();
  const url = document.getElementById("url-input").value.trim();
  const btn = document.getElementById("scan-btn");
  btn.disabled = true;

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.detail || "Failed to scan URL.");
      return;
    }
    renderSingleResult(data);
    loadHistory();
  } catch (err) {
    showError("Network error while calling /predict.");
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("batch-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError();
  const raw = document.getElementById("batch-input").value;
  const urls = raw.split(/\r?\n/).map((u) => u.trim()).filter(Boolean);
  if (!urls.length) {
    showError("Enter at least one URL.");
    return;
  }

  const btn = document.getElementById("batch-btn");
  btn.disabled = true;

  try {
    const res = await fetch("/batch-predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ urls }),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.detail || "Batch scan failed.");
      return;
    }

    batchResultCard.classList.remove("hidden");
    document.getElementById("batch-summary").textContent =
      `${data.total} scanned — ${data.phishing_count} phishing, ${data.legitimate_count} legitimate`;

    document.getElementById("batch-tbody").innerHTML = data.results
      .map(
        (r) => `
        <tr>
          <td class="url-cell">${escapeHtml(r.url)}</td>
          <td><span class="badge ${r.verdict}">${r.verdict.toUpperCase()}</span></td>
          <td><strong>${r.risk_score}</strong> / 100</td>
          <td>${r.risk_level}</td>
          <td class="muted">${r.latency_ms} ms</td>
        </tr>
      `
      )
      .join("");

    loadHistory();
  } catch {
    showError("Network error while calling /batch-predict.");
  } finally {
    btn.disabled = false;
  }
});

loadHealth();
loadHistory();