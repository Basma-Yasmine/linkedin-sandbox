const componentOrder = [
  "hook",
  "tone",
  "structure",
  "engagement",
  "clarity",
  "authenticity",
  "relevance",
  "safety",
  "length",
];

const state = {
  scenarioId: "",
  templateOutput: "",
  openaiEnabled: false,
  openaiModel: "",
  profile: localStorage.getItem("linkedin_sandbox_profile") || "Guest",
  lastComparison: null,
  historyRecords: [],
  historyStats: null,
  maxContentChars: 6000,
};

const els = {
  apiStatus: document.querySelector("#api-status"),
  form: document.querySelector("#scenario-form"),
  profileInput: document.querySelector("#profile-input"),
  actionType: document.querySelector("#action-type"),
  seedInput: document.querySelector("#seed-input"),
  generateBtn: document.querySelector("#generate-btn"),
  modelNote: document.querySelector("#model-note"),
  scenarioTitle: document.querySelector("#scenario-title"),
  scenarioChip: document.querySelector("#scenario-chip"),
  personaName: document.querySelector("#persona-name"),
  personaAudience: document.querySelector("#persona-audience"),
  scenarioTopic: document.querySelector("#scenario-topic"),
  scenarioInstruction: document.querySelector("#scenario-instruction"),
  feedList: document.querySelector("#feed-list"),
  contentA: document.querySelector("#content-a"),
  contentB: document.querySelector("#content-b"),
  templateABtn: document.querySelector("#template-a-btn"),
  templateBBtn: document.querySelector("#template-b-btn"),
  openaiABtn: document.querySelector("#openai-a-btn"),
  openaiBBtn: document.querySelector("#openai-b-btn"),
  compareBtn: document.querySelector("#compare-btn"),
  exportBtn: document.querySelector("#export-btn"),
  wordCountA: document.querySelector("#word-count-a"),
  wordCountB: document.querySelector("#word-count-b"),
  comparisonStatus: document.querySelector("#comparison-status"),
  resultsTitle: document.querySelector("#results-title"),
  totalReward: document.querySelector("#total-reward"),
  resultEmpty: document.querySelector("#result-empty"),
  resultContent: document.querySelector("#result-content"),
  comparisonCards: document.querySelector("#comparison-cards"),
  scoreGroups: document.querySelector("#score-groups"),
  comparisonDeltas: document.querySelector("#comparison-deltas"),
  engagementRate: document.querySelector("#engagement-rate"),
  impressions: document.querySelector("#impressions"),
  likes: document.querySelector("#likes"),
  comments: document.querySelector("#comments"),
  shares: document.querySelector("#shares"),
  saves: document.querySelector("#saves"),
  scoreOutcome: document.querySelector("#score-outcome"),
  strongestComponent: document.querySelector("#strongest-component"),
  weakestComponent: document.querySelector("#weakest-component"),
  componentBars: document.querySelector("#component-bars"),
  componentInsights: document.querySelector("#component-insights"),
  historyProfile: document.querySelector("#history-profile"),
  historyExportBtn: document.querySelector("#history-export-btn"),
  historyClearBtn: document.querySelector("#history-clear-btn"),
  historyStats: document.querySelector("#history-stats"),
  historyList: document.querySelector("#history-list"),
};

els.profileInput.value = state.profile;

function setStatus(text, online = true) {
  els.apiStatus.textContent = text;
  els.apiStatus.classList.toggle("offline", !online);
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Request failed.");
  }
  return payload;
}

async function checkStatus() {
  try {
    const payload = await fetchJson("/api/status");
    state.openaiEnabled = Boolean(payload.openai_enabled);
    state.openaiModel = payload.openai_model || "";
    state.maxContentChars = payload.max_content_chars || state.maxContentChars;
    els.openaiABtn.disabled = !state.openaiEnabled;
    els.openaiBBtn.disabled = !state.openaiEnabled;
    els.modelNote.textContent = state.openaiEnabled
      ? `OpenAI draft generation ready: ${state.openaiModel}`
      : "Set OPENAI_API_KEY to enable OpenAI draft generation.";
    setStatus("Connected", true);
  } catch (error) {
    setStatus("Offline", false);
    els.modelNote.textContent = "API server is not reachable.";
  }
}

async function loadScenario() {
  syncProfile();
  const params = new URLSearchParams({
    action_type: els.actionType.value,
    seed: els.seedInput.value || "42",
  });

  setBusy(true);
  try {
    const payload = await fetchJson(`/api/scenario?${params.toString()}`);
    renderScenario(payload);
    clearResult();
    await loadHistory();
    setStatus("Connected", true);
  } catch (error) {
    setStatus(error.message, false);
  } finally {
    setBusy(false);
  }
}

async function generateDraft(target, source) {
  if (!state.scenarioId) {
    setStatus("Generate scenario", false);
    return;
  }
  setBusy(true);
  try {
    const payload = await fetchJson("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario_id: state.scenarioId,
        source,
      }),
    });
    target.value = payload.content;
    updateWordCounts();
    if (state.lastComparison) clearResult();
    setStatus(source === "openai" ? "OpenAI draft ready" : "Draft loaded", true);
  } catch (error) {
    setStatus(error.message, false);
  } finally {
    setBusy(false);
  }
}

async function compareDrafts() {
  if (!state.scenarioId) {
    setStatus("Generate scenario", false);
    return;
  }
  if (els.contentA.value.length > state.maxContentChars || els.contentB.value.length > state.maxContentChars) {
    setStatus(`Drafts must be ${state.maxContentChars} characters or less`, false);
    return;
  }
  syncProfile();

  setBusy(true);
  try {
    const payload = await fetchJson("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario_id: state.scenarioId,
        profile: state.profile,
        drafts: [
          { label: "Draft A", content: els.contentA.value },
          { label: "Draft B", content: els.contentB.value },
        ],
      }),
    });
    state.lastComparison = payload;
    renderComparison(payload);
    await loadHistory();
    setStatus("Compared", true);
  } catch (error) {
    setStatus(error.message, false);
  } finally {
    setBusy(false);
  }
}

async function loadHistory() {
  const params = new URLSearchParams({ profile: state.profile });
  try {
    const payload = await fetchJson(`/api/history?${params.toString()}`);
    renderHistory(payload.history || [], payload.stats || null);
  } catch (error) {
    renderHistory([], null);
  }
}

function renderScenario(payload) {
  const { scenario } = payload;
  const { persona } = scenario;
  state.scenarioId = payload.scenario_id;
  state.templateOutput = payload.template_output;

  els.scenarioTitle.textContent = `${persona.name}, ${persona.role}`;
  els.scenarioChip.textContent = scenario.action_type;
  els.personaName.textContent = `${persona.name} (${persona.role})`;
  els.personaAudience.textContent = persona.audience;
  els.scenarioTopic.textContent = scenario.topic;
  els.scenarioInstruction.textContent = scenario.instruction;
  els.contentA.value = "";
  els.contentB.value = "";
  state.lastComparison = null;
  updateWordCounts();

  els.feedList.replaceChildren(
    ...scenario.feed.map((post) => {
      const item = document.createElement("li");
      const heading = document.createElement("strong");
      const meta = document.createElement("span");
      const text = document.createElement("p");
      heading.textContent = post.author;
      meta.textContent = `${post.role} | engagement ${post.engagement_rate}`;
      text.textContent = post.text;
      item.append(heading, meta, text);
      return item;
    }),
  );
}

function renderComparison(payload) {
  const winner = payload.results.find((item) => item.label === payload.winner_label) || payload.results[0];
  const { engagement, reward_breakdown: breakdown, summary } = winner;
  els.resultsTitle.textContent = `${payload.winner_label} wins`;
  els.totalReward.textContent = Number(payload.winner_reward).toFixed(3);
  els.scoreOutcome.textContent = payload.report && payload.report.summary
    ? payload.report.summary
    : comparisonOutcomeText(payload);
  els.engagementRate.textContent = engagement.engagement_rate_low !== undefined
    ? `${formatPercent(engagement.engagement_rate)} (${formatPercent(engagement.engagement_rate_low)}-${formatPercent(engagement.engagement_rate_high)})`
    : formatPercent(engagement.engagement_rate);
  els.impressions.textContent = formatNumber(engagement.impressions);
  els.likes.textContent = formatNumber(engagement.likes);
  els.comments.textContent = formatNumber(engagement.comments);
  els.shares.textContent = formatNumber(engagement.shares);
  els.saves.textContent = formatNumber(engagement.saves);
  els.strongestComponent.textContent = `Strongest: ${summary.strongest_component}`;
  els.weakestComponent.textContent = `Weakest: ${summary.weakest_component}`;
  els.resultEmpty.hidden = true;
  els.resultContent.hidden = false;
  els.comparisonStatus.textContent = `${payload.winner_label} wins`;
  els.exportBtn.disabled = false;

  els.comparisonCards.replaceChildren(...payload.results.map((result) => comparisonCard(result, payload.winner_label)));
  renderScoreGroups(winner.score_groups);
  renderComparisonDeltas(payload.report);
  els.componentBars.replaceChildren(
    ...componentOrder.map((name) => componentRow(name, Number(breakdown[name] || 0))),
  );
  renderInsights(winner.diagnostics);
}

function comparisonCard(result, winnerLabel) {
  const card = document.createElement("article");
  const title = document.createElement("strong");
  const reward = document.createElement("span");
  const meta = document.createElement("small");
  const confidence = result.summary.confidence && result.summary.confidence.label
    ? ` | Confidence: ${result.summary.confidence.label}`
    : "";
  card.className = result.label === winnerLabel ? "comparison-card winner" : "comparison-card";
  title.textContent = result.label;
  reward.textContent = Number(result.reward).toFixed(3);
  meta.textContent = `Best: ${result.summary.strongest_component} | Weakest: ${result.summary.weakest_component}${confidence}`;
  card.append(title, reward, meta);
  return card;
}

function renderScoreGroups(groups) {
  if (!groups) {
    els.scoreGroups.replaceChildren();
    return;
  }
  const labels = {
    content_quality: "Content quality",
    safety: "Safety",
    simulated_engagement: "Engagement",
  };
  els.scoreGroups.replaceChildren(...Object.entries(groups).map(([key, value]) => {
    const item = document.createElement("article");
    const label = document.createElement("strong");
    const score = document.createElement("span");
    item.className = "score-group";
    label.textContent = labels[key] || key;
    score.textContent = Number(value).toFixed(2);
    item.append(label, score);
    return item;
  }));
}

function renderComparisonDeltas(report) {
  if (!report || !report.deciding_components || !report.deciding_components.length) {
    els.comparisonDeltas.replaceChildren();
    return;
  }
  const title = document.createElement("strong");
  title.textContent = "Why it won";
  const list = document.createElement("ul");
  report.deciding_components.forEach((item) => {
    const row = document.createElement("li");
    row.textContent = `${item.component}: +${Number(item.delta).toFixed(2)}`;
    list.append(row);
  });
  if (report.tradeoffs && report.tradeoffs.length) {
    const tradeoff = document.createElement("small");
    tradeoff.textContent = `Tradeoff: ${report.tradeoffs.map((item) => `${item.component} ${Number(item.delta).toFixed(2)}`).join(", ")}`;
    els.comparisonDeltas.replaceChildren(title, list, tradeoff);
    return;
  }
  els.comparisonDeltas.replaceChildren(title, list);
}

function componentRow(name, value) {
  const row = document.createElement("div");
  const label = document.createElement("span");
  const track = document.createElement("div");
  const fill = document.createElement("div");
  const score = document.createElement("span");

  row.className = "component-row";
  track.className = "bar-track";
  fill.className = "bar-fill";
  if (value < 0.5) fill.classList.add("low");
  if (value >= 0.5 && value < 0.75) fill.classList.add("mid");
  fill.style.width = `${Math.max(0, Math.min(100, value * 100))}%`;
  label.textContent = name;
  score.textContent = value.toFixed(2);

  track.append(fill);
  row.append(label, track, score);
  return row;
}

function renderInsights(diagnostics) {
  if (!diagnostics || !diagnostics.components) {
    els.componentInsights.replaceChildren();
    return;
  }

  const cards = [];
  const confidenceCard = document.createElement("article");
  const confidenceTitle = document.createElement("strong");
  const confidenceText = document.createElement("p");
  confidenceCard.className = "insight-card";
  confidenceTitle.textContent = `Confidence: ${diagnostics.confidence.label}`;
  confidenceText.textContent = diagnostics.confidence.reason;
  confidenceCard.append(confidenceTitle, confidenceText);
  cards.push(confidenceCard);

  if (diagnostics.warnings && diagnostics.warnings.length) {
    const warningCard = document.createElement("article");
    const warningTitle = document.createElement("strong");
    const warningText = document.createElement("p");
    warningCard.className = "insight-card warning";
    warningTitle.textContent = `${diagnostics.warnings.length} safety warning${diagnostics.warnings.length === 1 ? "" : "s"}`;
    warningText.textContent = diagnostics.warnings.join(" ");
    warningCard.append(warningTitle, warningText);
    cards.push(warningCard);
  }

  const weakest = componentOrder
    .map((name) => [name, diagnostics.components[name]])
    .filter(([, item]) => item)
    .sort((a, b) => a[1].score - b[1].score)
    .slice(0, 4);

  weakest.forEach(([name, item]) => {
    const card = document.createElement("article");
    const title = document.createElement("strong");
    const detail = document.createElement("p");
    const recommendation = document.createElement("small");
    card.className = "insight-card";
    title.textContent = `${name}: ${item.assessment}`;
    detail.textContent = item.description;
    recommendation.textContent = item.recommendation;
    card.append(title, detail, recommendation);
    cards.push(card);
  });

  els.componentInsights.replaceChildren(...cards);
}

function renderHistory(records, stats) {
  state.historyRecords = records;
  state.historyStats = stats;
  els.historyProfile.textContent = state.profile;
  renderHistoryStats(stats);
  if (!records.length) {
    els.historyList.replaceChildren(Object.assign(document.createElement("p"), {
      className: "history-empty",
      textContent: "No saved scores yet.",
    }));
    return;
  }
  els.historyList.replaceChildren(...records.map((record) => {
    const item = document.createElement("article");
    const title = document.createElement("strong");
    const reward = document.createElement("span");
    const detail = document.createElement("small");
    const actions = document.createElement("div");
    const deleteButton = document.createElement("button");
    item.className = "history-item";
    title.textContent = `${record.label} | ${record.scenario.topic}`;
    reward.textContent = Number(record.reward).toFixed(3);
    detail.textContent = `${record.scenario.action_type} for ${record.scenario.persona.name || "persona"}`;
    actions.className = "history-item-actions";
    deleteButton.type = "button";
    deleteButton.className = "secondary compact";
    deleteButton.textContent = "Delete";
    deleteButton.addEventListener("click", () => deleteHistoryRecord(record.id));
    actions.append(deleteButton);
    item.append(title, reward, detail, actions);
    return item;
  }));
}

function renderHistoryStats(stats) {
  if (!stats || !stats.count) {
    els.historyStats.replaceChildren();
    els.historyExportBtn.disabled = true;
    els.historyClearBtn.disabled = true;
    return;
  }
  els.historyExportBtn.disabled = false;
  els.historyClearBtn.disabled = false;
  const items = [
    ["Saved", stats.count],
    ["Avg reward", Number(stats.average_reward).toFixed(3)],
    ["Best", stats.best_reward === null ? "-" : Number(stats.best_reward).toFixed(3)],
  ];
  els.historyStats.replaceChildren(...items.map(([label, value]) => {
    const group = document.createElement("div");
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    description.textContent = value;
    group.append(term, description);
    return group;
  }));
}

function clearResult() {
  els.resultsTitle.textContent = "Reward score";
  els.totalReward.textContent = "-";
  els.comparisonStatus.textContent = "A/B test";
  els.resultEmpty.hidden = false;
  els.resultContent.hidden = true;
  els.exportBtn.disabled = true;
  state.lastComparison = null;
  els.comparisonCards.replaceChildren();
  els.scoreGroups.replaceChildren();
  els.comparisonDeltas.replaceChildren();
  els.componentBars.replaceChildren();
  els.componentInsights.replaceChildren();
}

function updateWordCounts() {
  els.wordCountA.textContent = `${countWords(els.contentA.value)} words`;
  els.wordCountB.textContent = `${countWords(els.contentB.value)} words`;
}

function countWords(value) {
  return value.trim().split(/\s+/).filter(Boolean).length;
}

function syncProfile() {
  state.profile = (els.profileInput.value || "Guest").trim() || "Guest";
  localStorage.setItem("linkedin_sandbox_profile", state.profile);
  els.historyProfile.textContent = state.profile;
}

function setBusy(isBusy) {
  els.generateBtn.disabled = isBusy;
  els.compareBtn.disabled = isBusy;
  els.templateABtn.disabled = isBusy || !state.templateOutput;
  els.templateBBtn.disabled = isBusy || !state.templateOutput;
  els.openaiABtn.disabled = isBusy || !state.openaiEnabled;
  els.openaiBBtn.disabled = isBusy || !state.openaiEnabled;
}

function formatNumber(value) {
  return new Intl.NumberFormat("en").format(value);
}

function formatPercent(value) {
  return `${Math.round(Number(value) * 1000) / 10}%`;
}

function comparisonOutcomeText(payload) {
  const sorted = [...payload.results].sort((a, b) => b.reward - a.reward);
  const winner = sorted[0];
  const runnerUp = sorted[1];
  const margin = runnerUp ? Number(winner.reward - runnerUp.reward).toFixed(3) : "0.000";
  return `${winner.label} scored higher by ${margin}. Its strongest signal is ${winner.summary.strongest_component}; weakest is ${winner.summary.weakest_component}.`;
}

function exportLastComparison() {
  if (!state.lastComparison) {
    setStatus("Compare first", false);
    return;
  }
  const exportPayload = {
    exported_at: new Date().toISOString(),
    profile: state.profile,
    scenario_id: state.scenarioId,
    comparison: state.lastComparison,
  };
  downloadJson(exportPayload, `linkedin-sandbox-${Date.now()}.json`);
  setStatus("Exported", true);
}

async function exportHistory() {
  const params = new URLSearchParams({ profile: state.profile });
  try {
    const payload = await fetchJson(`/api/history/export?${params.toString()}`);
    downloadJson({
      exported_at: new Date().toISOString(),
      profile: state.profile,
      history: payload.history || [],
      stats: payload.stats || {},
    }, `linkedin-sandbox-history-${Date.now()}.json`);
    setStatus("History exported", true);
  } catch (error) {
    setStatus(error.message, false);
  }
}

async function deleteHistoryRecord(recordId) {
  const params = new URLSearchParams({ profile: state.profile, record_id: recordId });
  try {
    const payload = await fetchJson(`/api/history?${params.toString()}`, { method: "DELETE" });
    renderHistory(payload.history || [], payload.stats || null);
    setStatus("History item deleted", true);
  } catch (error) {
    setStatus(error.message, false);
  }
}

async function clearHistory() {
  if (!window.confirm(`Clear saved scores for ${state.profile}?`)) {
    return;
  }
  const params = new URLSearchParams({ profile: state.profile, clear: "true" });
  try {
    const payload = await fetchJson(`/api/history?${params.toString()}`, { method: "DELETE" });
    renderHistory(payload.history || [], payload.stats || null);
    setStatus("History cleared", true);
  } catch (error) {
    setStatus(error.message, false);
  }
}

function downloadJson(payload, filename) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  loadScenario();
});

els.templateABtn.addEventListener("click", () => generateDraft(els.contentA, "template"));
els.templateBBtn.addEventListener("click", () => generateDraft(els.contentB, "template"));
els.openaiABtn.addEventListener("click", () => generateDraft(els.contentA, "openai"));
els.openaiBBtn.addEventListener("click", () => generateDraft(els.contentB, "openai"));
els.compareBtn.addEventListener("click", compareDrafts);
els.exportBtn.addEventListener("click", exportLastComparison);
els.historyExportBtn.addEventListener("click", exportHistory);
els.historyClearBtn.addEventListener("click", clearHistory);
els.profileInput.addEventListener("change", () => {
  syncProfile();
  loadHistory();
});
els.contentA.addEventListener("input", handleDraftInput);
els.contentB.addEventListener("input", handleDraftInput);

function handleDraftInput() {
  updateWordCounts();
  if (state.lastComparison) clearResult();
}

checkStatus();
loadScenario();
