/* Live API bridge for the Stitch-generated VoxLens screens. */
(() => {
  const API = "/api";
  const page = location.pathname.split("/").pop() || "index.html";

  const routes = {
    home: "home.html",
    overview: "overview.html",
    aspects: "aspects.html",
    "ask-rag-sql": "ask.html",
    models: "models.html",
    "drift-monitoring": "drift.html",
    "live-demo": "demo.html",
  };

  async function request(path, init) {
    const response = await fetch(API + path, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    });
    if (!response.ok) {
      let detail = response.statusText;
      try { detail = (await response.json()).detail || detail; } catch (_) {}
      throw new Error(`${response.status} ${detail}`);
    }
    return { data: await response.json(), headers: response.headers };
  }
  const get = (path) => request(path).then((result) => result.data);
  const post = (path, body) => request(path, { method: "POST", body: JSON.stringify(body) });

  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
  const fmt = (value, digits = 0) => {
    const [integer, decimal] = Number(value ?? 0).toFixed(digits).split(".");
    const grouped = integer.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    return decimal ? `${grouped}.${decimal}` : grouped;
  };

  function textNodes() {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
      if (walker.currentNode.nodeValue.trim()) nodes.push(walker.currentNode);
    }
    return nodes;
  }
  function replaceExact(target, value, nth = 0) {
    const matches = textNodes().filter((node) => node.nodeValue.trim() === target);
    if (matches[nth]) {
      matches[nth].nodeValue = matches[nth].nodeValue.replace(target, value);
    }
  }
  function replaceAllExact(target, value) {
    textNodes().filter((node) => node.nodeValue.trim() === target).forEach((node) => {
      node.nodeValue = node.nodeValue.replace(target, value);
    });
  }
  function replaceStartsWith(prefix, value) {
    const matches = Array.from(document.querySelectorAll("body *")).filter((element) =>
      element.textContent.trim().startsWith(prefix)
    );
    matches.sort((a, b) => a.textContent.length - b.textContent.length);
    if (matches[0]) matches[0].textContent = value;
  }
  function replaceSequence(values, replacements) {
    const nodes = textNodes();
    values.forEach((target, index) => {
      const match = nodes.find((node) => node.nodeValue.trim() === target);
      if (match && replacements[index] !== undefined) {
        match.nodeValue = match.nodeValue.replace(target, replacements[index]);
      }
    });
  }
  function ribbon(message, ok = true) {
    const main = document.querySelector("main");
    if (!main) return;
    let bar = document.getElementById("live-api-ribbon");
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "live-api-ribbon";
      bar.className = "mb-space-md flex items-center gap-2 rounded border px-space-md py-2 font-label-xs text-label-xs tracking-wider uppercase";
      main.prepend(bar);
    }
    bar.className += ` ${ok ? "border-tertiary/40 bg-tertiary/10 text-tertiary" : "border-error/40 bg-error/10 text-error"}`;
    bar.textContent = `LIVE API // ${message}`;
  }
  function setText(id, value) {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
  }
  function setWidth(id, value) {
    const element = document.getElementById(id);
    if (element) element.style.width = `${Math.max(0, Math.min(100, Number(value) || 0))}%`;
  }

  document.querySelectorAll("nav a[data-path]").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      location.href = "/stitch/" + (routes[link.dataset.path] || "overview.html");
    });
  });
  document.addEventListener("keydown", (event) => {
    if (!(event.metaKey || event.ctrlKey)) return;
    if (event.key === "0") {
      event.preventDefault();
      location.href = "/stitch/home.html";
      return;
    }
    const index = Number(event.key) - 1;
    const target = ["overview", "aspects", "ask-rag-sql", "models", "drift-monitoring", "live-demo"][index];
    if (target) {
      event.preventDefault();
      location.href = "/stitch/" + routes[target];
    }
  });

  async function commonHeader() {
    try {
      const health = await get("/health");
      replaceExact("OK", health.status.toUpperCase());
      replaceExact("qdrant-prod", "pgvector / HNSW");
      replaceExact("roberta-l-v4.2 / distilbert-quant", `${health.model_name} / ${health.model_version}`);
      replaceExact("voc_daily [04:00 UTC]", `voc_daily [${health.status}]`);
      replaceExact("200k vect", "200,900 vect");
      return health;
    } catch (error) {
      ribbon(error.message, false);
      return null;
    }
  }

  async function overview() {
    try {
      const [trend, aspects, comparison] = await Promise.all([
        get("/v1/stats/sentiment-trend?granularity=month"),
        get("/v1/stats/top-aspects?limit=5"),
        get("/v1/model-comparison?dataset=llm_test_1500"),
      ]);
      const points = trend.points || [];
      const total = points.reduce((sum, point) => sum + point.count, 0);
      const byLabel = points.reduce((counts, point) => {
        counts[point.label] = (counts[point.label] || 0) + point.count;
        return counts;
      }, {});
      const share = (label) => (total ? (100 * (byLabel[label] || 0)) / total : 0);
      const positive = share("positive");
      const neutral = share("neutral");
      const negative = share("negative");
      replaceExact("214,890", fmt(total));
      replaceExact("avg 7,163 docs/day", `${fmt(points.length)} monthly buckets`);
      replaceExact("+12.4%", `${positive.toFixed(1)}% POS`);
      replaceAllExact("68.4%", `${positive.toFixed(1)}%`);
      replaceAllExact("19.2%", `${neutral.toFixed(1)}%`);
      replaceAllExact("12.4%", `${negative.toFixed(1)}%`);
      const production = (comparison.rows || []).find((row) => row.model_name === "distilbert") || {};
      replaceExact("14.2ms", `${fmt(production.single_p95_ms, 2)}ms`);
      replaceExact("0.942", fmt(production.macro_f1, 4));
      replaceExact("$0.018", `$${fmt(production.cost_per_1k_usd, 6)}`);
      const counts = (aspects.aspects || []).map((item) => `${fmt(item.count)} (${fmt(item.share * 100, 1)}%)`);
      replaceSequence(["42,180 (19.6%)", "36,940 (17.2%)", "28,410 (13.2%)", "21,050 (9.8%)", "18,620 (8.7%)"], counts);
      ribbon(`${fmt(total)} reviews / ${points.length} months / ${(aspects.aspects || []).length} top aspects`);
    } catch (error) {
      ribbon(error.message, false);
    }
  }

  async function aspectsPage() {
    const rows = document.getElementById("aspect-rows");
    async function run() {
      const query = new URLSearchParams({ limit: document.getElementById("aspect-limit").value });
      const category = document.getElementById("aspect-category").value.trim();
      const sentiment = document.getElementById("aspect-sentiment").value;
      if (category) query.set("category", category);
      if (sentiment) query.set("sentiment", sentiment);
      try {
        const data = await get(`/v1/stats/top-aspects?${query}`);
        const items = data.aspects || [];
        rows.innerHTML = items.length
          ? items.map((item, index) => `<tr class="hover:bg-surface-container"><td class="py-2 px-space-md text-outline">${String(index + 1).padStart(2, "0")}</td><td class="py-2 px-space-md text-on-surface">${esc(item.aspect)}</td><td class="py-2 px-space-md text-right font-mono text-on-surface">${fmt(item.count)}</td><td class="py-2 px-space-md text-right font-mono text-primary">${fmt(item.share * 100, 1)}%</td></tr>`).join("")
          : '<tr><td colspan="4" class="py-4 px-space-md text-outline">No aspects for these filters</td></tr>';
        ribbon(`${items.length} aspects from /v1/stats/top-aspects`);
      } catch (error) {
        rows.innerHTML = `<tr><td colspan="4" class="py-4 px-space-md text-error">${esc(error.message)}</td></tr>`;
        ribbon(error.message, false);
      }
    }
    document.getElementById("aspect-run").addEventListener("click", run);
    run();
  }

  async function askPage() {
    const input = document.getElementById("prompt-input");
    const counter = document.getElementById("char-counter");
    const button = document.getElementById("execute-btn");
    const sources = document.getElementById("sources-container");
    const updateCounter = () => setText("char-counter", `${input.value.length}/500`);
    input.addEventListener("input", updateCounter);
    updateCounter();
    document.getElementById("clear-btn").addEventListener("click", () => {
      input.value = "";
      updateCounter();
      input.focus();
    });
    button.addEventListener("click", async () => {
      const question = input.value.trim();
      if (!question) return;
      button.disabled = true;
      button.textContent = "EXECUTING…";
      try {
        const { data } = await post("/v1/ask", { question });
        replaceStartsWith("Customers frequently praise", data.answer);
        replaceStartsWith("Route: Retrieved reviews", `Route: ${data.route} • GROUNDED ANSWER`);
        replaceStartsWith("Latency: 342 ms", `Latency: ${fmt(data.latency_ms)} ms`);
        replaceStartsWith("Cost: $0.0018 USD", `Cost: $${fmt(data.cost_usd, 5)} USD`);
        replaceStartsWith("Grounded (3 citations)", data.abstained ? "ABSTAINED — insufficient evidence" : `Grounded (${data.citations.length} citations)`);
        sources.innerHTML = data.sources.map((source, index) => `
          <div class="p-space-md rounded bg-surface-container-lowest shadow-md flex flex-col gap-space-xs" id="src-${index + 1}">
            <div class="flex items-center justify-between">
              <span class="text-primary font-label-xs">[${index + 1}] ${esc(source.review_id)}</span>
              <span class="text-tertiary font-mono">${fmt(source.score, 3)}</span>
            </div>
            <p class="text-on-surface-variant font-body-md">${esc(source.snippet)}</p>
            <div class="text-outline font-label-xs uppercase">${esc(source.label || "—")} / ${esc(source.category || "—")}</div>
          </div>`).join("") || '<p class="text-outline font-body-md">No evidence retrieved.</p>';
        ribbon(`/v1/ask answered via ${data.route} in ${fmt(data.latency_ms)} ms`);
      } catch (error) {
        ribbon(error.message, false);
      } finally {
        button.disabled = false;
        button.textContent = "EXECUTE QUERY";
      }
    });
  }

  async function modelsPage() {
    const rows = document.getElementById("model-rows");
    async function run() {
      const dataset = document.getElementById("model-dataset").value;
      try {
        const data = await get(`/v1/model-comparison?dataset=${encodeURIComponent(dataset)}`);
        setText("model-source", data.path);
        rows.innerHTML = (data.rows || []).map((row) => `<tr class="hover:bg-surface-container">
          <td class="py-2 px-space-md text-on-surface">${esc(row.model_name)}</td>
          <td class="py-2 px-space-md text-outline">${esc(row.model_version)}</td>
          <td class="py-2 px-space-md text-right font-mono">${fmt(row.accuracy, 4)}</td>
          <td class="py-2 px-space-md text-right font-mono text-primary">${fmt(row.macro_f1, 4)}</td>
          <td class="py-2 px-space-md text-right font-mono">${fmt(row.single_p50_ms, 2)}</td>
          <td class="py-2 px-space-md text-right font-mono">${fmt(row.single_p95_ms, 2)}</td>
          <td class="py-2 px-space-md text-right font-mono">${fmt(row.single_p99_ms, 2)}</td>
          <td class="py-2 px-space-md text-right font-mono text-tertiary">$${fmt(row.cost_per_1k_usd, 6)}</td>
          <td class="py-2 px-space-md text-right font-mono">$${fmt(row.monthly_cost_usd, 4)}</td></tr>`).join("") || '<tr><td colspan="9" class="py-4 px-space-md text-outline">No rows</td></tr>';
        ribbon(`${(data.rows || []).length} measured rows from ${dataset}`);
      } catch (error) {
        rows.innerHTML = `<tr><td colspan="9" class="py-4 px-space-md text-error">${esc(error.message)}</td></tr>`;
        ribbon(error.message, false);
      }
    }
    document.getElementById("model-dataset").addEventListener("change", run);
    run();
  }

  async function driftPage() {
    try {
      const { report } = await get("/v1/drift/latest");
      if (!report) { ribbon("No drift report yet — run voc_daily", false); return; }
      const details = report.details || {};
      const columns = Object.entries(details.columns || {});
      replaceExact("NO DRIFT DETECTED", report.drift_detected ? "DRIFT DETECTED" : "NO DRIFT DETECTED");
      replaceExact("2025-05-07 to 2025-05-14 (7d rolling)", `${report.window_start} to ${report.window_end}`);
      replaceExact("scheduled__2025-05-14T02:00:00+00:00", `report id ${report.id}`);
      replaceExact("0.0%", `${fmt((details.drift_share || 0) * 100, 1)}%`);
      replaceExact("0 / 5 drifted", `${columns.filter(([, value]) => value.drifted).length} / ${columns.length} drifted`);
      replaceExact("124,800", fmt(details.n_reference));
      replaceExact("18,432", fmt(details.n_current));
      replaceExact("Baseline Q1-2025", "validation reference");
      replaceExact("Last 7d production batch", "incoming batch");
      replaceSequence(["0.0312", "0.0284", "0.0149", "0.0195", "0.0410"], columns.map(([, value]) => fmt(value.score, 4)));
      replaceAllExact("Stable / No Drift", report.drift_detected ? "CHECK" : "Stable / No Drift");
      replaceExact("HTML Report: reports/drift/voc_daily_2025-05-14T02-00-00Z.html", `HTML Report: ${report.report_path}`);
      ribbon(`drift_detected=${report.drift_detected} share=${fmt((details.drift_share || 0) * 100, 1)}%`);
    } catch (error) {
      ribbon(error.message, false);
    }
  }

  async function demoPage() {
    const input = document.getElementById("review-input");
    const counter = document.getElementById("char-counter");
    const menu = document.getElementById("model-menu");
    const selected = document.getElementById("selected-model-text");
    let chosenModel = "";
    window.updateCharCount = () => setText("char-counter", `${input.value.length} / 5000 UTF-8 characters`);
    input.addEventListener("input", window.updateCharCount);
    window.updateCharCount();
    try {
      const models = await get("/v1/models");
      selected.textContent = `Production (${models.production})`;
      menu.innerHTML = `<button class="w-full text-left px-space-md py-2 hover:bg-surface-container" data-model="">Production (${esc(models.production)})</button>` +
        (models.models || []).map((item) => `<button class="w-full text-left px-space-md py-2 hover:bg-surface-container" data-model="${esc(item.name)}">${esc(item.name)} (${esc(item.version)})</button>`).join("");
      menu.querySelectorAll("button[data-model]").forEach((button) => button.addEventListener("click", () => {
        chosenModel = button.dataset.model;
        selected.textContent = button.textContent.trim();
        menu.classList.add("hidden");
      }));
      document.getElementById("model-dropdown-root").querySelector("button").addEventListener("click", () => menu.classList.toggle("hidden"));
    } catch (error) {
      ribbon(error.message, false);
    }
    window.scoreReview = async () => {
      const text = input.value.trim();
      if (!text) { ribbon("Text must be 1-5000 characters", false); return; }
      const button = document.getElementById("score-btn");
      button.disabled = true;
      button.textContent = "SCORING…";
      try {
        const { data, headers } = await post("/v1/predict", chosenModel ? { text, model: chosenModel } : { text });
        const probabilities = data.probabilities || {};
        const top = Object.entries(probabilities).sort((a, b) => b[1] - a[1])[0] || ["—", 0];
        setText("telemetry-model", `${data.model_name} / ${data.model_version}`);
        setText("telemetry-latency", `${fmt(data.latency_ms, 1)} ms`);
        setText("sentiment-label", data.label.toUpperCase());
        setText("confidence-val", `${fmt(top[1] * 100, 1)}%`);
        ["negative", "neutral", "positive"].forEach((label) => {
          const pct = (probabilities[label] || 0) * 100;
          const short = label.slice(0, 3);
          setText(`${short}-pct`, `${fmt(pct, 1)}%`);
          setWidth(`${short}-bar`, pct);
        });
        setText("aspect-count", `${(data.aspects || []).length} Detected`);
        document.getElementById("aspects-container").innerHTML = (data.aspects || []).map((aspect) => `
          <div class="flex items-center justify-between rounded bg-surface-container-lowest px-space-md py-2">
            <span class="text-primary font-label-sm">${esc(aspect.aspect)}</span>
            <span class="text-on-surface-variant font-body-sm">${esc(aspect.sentiment)} · ${esc(aspect.span)}</span>
          </div>`).join("") || '<p class="text-outline font-body-sm">No aspects detected</p>';
        setText("trace-id", headers.get("x-request-id") || "live");
        ribbon(`/v1/predict ${data.label} in ${fmt(data.latency_ms)} ms`);
      } catch (error) {
        ribbon(error.message, false);
      } finally {
        button.disabled = false;
        button.textContent = "SCORE REVIEW";
      }
    };
    document.getElementById("score-btn").addEventListener("click", () => window.scoreReview());
  }

  async function main() {
    await commonHeader();
    if (page === "overview.html") await overview();
    else if (page === "aspects.html") await aspectsPage();
    else if (page === "ask.html") await askPage();
    else if (page === "models.html") await modelsPage();
    else if (page === "drift.html") await driftPage();
    else if (page === "demo.html") await demoPage();
  }
  document.addEventListener("DOMContentLoaded", main);
})();
