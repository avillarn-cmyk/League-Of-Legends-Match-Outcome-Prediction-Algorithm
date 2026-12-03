const form = document.querySelector("#prediction-form");
const resultPanel = document.querySelector("#result");
const errorMessage = document.querySelector("#error-message");
const submitButton = form.querySelector("button[type='submit']");
const stageSelect = document.querySelector("#prediction-stage");
const algorithmSelect = document.querySelector("#model-algorithm");
const snapshotInputs = document.querySelector("#snapshot-inputs");
const snapshotControl = document.querySelector("#snapshot-control");
const firstBloodSelect = document.querySelector("#first-blood-side");

function createChampionSelect(side, kind, slot, champions) {
  const label = document.createElement("label");
  label.htmlFor = `${side}-${kind}-${slot}`;
  label.textContent = `${kind === "picks" ? "Pick" : "Ban"} ${slot + 1}`;

  const select = document.createElement("select");
  select.id = label.htmlFor;
  select.name = label.htmlFor;
  select.required = true;

  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = "Select champion";
  select.append(placeholder);

  for (const champion of champions) {
    const option = document.createElement("option");
    option.value = champion;
    option.textContent = champion;
    select.append(option);
  }

  label.append(select);
  return label;
}

function populateDraftInputs(champions) {
  for (const side of ["blue", "red"]) {
    for (const kind of ["picks", "bans"]) {
      const container = document.querySelector(`#${side}-${kind}`);
      for (let slot = 0; slot < 5; slot++) {
        container.append(createChampionSelect(side, kind, slot, champions));
      }
    }
  }
}

function readDraftSide(side) {
  const readGroup = (kind) =>
    Array.from(
      document.querySelectorAll(`#${side}-${kind} select`),
      (select) => select.value,
    );

  return {
    picks: readGroup("picks"),
    bans: readGroup("bans"),
  };
}

function readSideStats(side) {
  const numberValue = (name) =>
    Number(form.elements.namedItem(`${side}-${name}`).value);

  return {
    kills: numberValue("kills"),
    deaths: numberValue("deaths"),
    assists: numberValue("assists"),
    gold: numberValue("gold"),
    xp: numberValue("xp"),
    cs: numberValue("cs"),
  };
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
  resultPanel.hidden = true;
}

function setPredictionStage() {
  const inGame = stageSelect.value !== "pre_match";
  snapshotInputs.hidden = !inGame;
  snapshotControl.hidden = !inGame;
  for (const input of snapshotInputs.querySelectorAll("input")) {
    input.disabled = !inGame;
  }
  document.querySelector("#stage-hint").textContent = inGame
    ? "Enter team-wide totals, not one player's stats, from the selected minute."
    : "Choose all five picks and all five bans for each side.";
  resultPanel.hidden = true;
  errorMessage.hidden = true;
}

function validateDraft(draft) {
  const picks = [...draft.blue.picks, ...draft.red.picks];
  if (new Set(picks).size !== picks.length) {
    throw new Error("A champion cannot be picked more than once.");
  }

  const selectedPicks = new Set(picks);
  const bans = [...draft.blue.bans, ...draft.red.bans];
  if (bans.some((champion) => selectedPicks.has(champion))) {
    throw new Error("A picked champion cannot also be banned.");
  }
}

async function loadAppData() {
  const status = document.querySelector("#model-status");
  try {
    const [healthResponse, optionsResponse] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/options"),
    ]);
    const [health, options] = await Promise.all([
      healthResponse.json(),
      optionsResponse.json(),
    ]);
    if (!healthResponse.ok) {
      throw new Error(health.detail || "The models could not be loaded.");
    }
    if (!optionsResponse.ok) {
      throw new Error(options.detail || "Champion options could not be loaded.");
    }

    populateDraftInputs(options.champions);
    const summary = Object.entries(health.models)
      .map(([stage, stageModels]) => {
        const label = stage === "pre_match" ? "draft" : `${stage}m`;
        const model = Object.values(stageModels)[0];
        return `${label}: ${model.matches.toLocaleString()} matches`;
      })
      .join(" · ");
    status.textContent = `Both algorithms ready · ${summary}`;
    submitButton.disabled = false;
  } catch (error) {
    status.textContent = "Models unavailable";
    showError(error.message);
  }
}

stageSelect.addEventListener("change", setPredictionStage);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorMessage.hidden = true;
  submitButton.disabled = true;
  submitButton.textContent = "Estimating…";

  const draft = {
    blue: readDraftSide("blue"),
    red: readDraftSide("red"),
  };

  try {
    validateDraft(draft);
    const request = {
      stage: stageSelect.value,
      algorithm: algorithmSelect.value,
      draft,
      user_side: document.querySelector("#user-side").value,
    };
    if (request.stage !== "pre_match") {
      request.blue_stats = readSideStats("blue");
      request.red_stats = readSideStats("red");
      request.first_blood_side = firstBloodSelect.value;
    }

    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    const body = await response.json();
    if (!response.ok) {
      const details = Array.isArray(body.detail)
        ? body.detail.map((item) => item.msg).join(", ")
        : body.detail;
      throw new Error(details || "Prediction failed. Check the match inputs.");
    }

    document.querySelector("#blue-percent").textContent =
      `${body.blue_win_percent.toFixed(1)}%`;
    document.querySelector("#red-percent").textContent =
      `${body.red_win_percent.toFixed(1)}%`;
    document.querySelector("#blue-bar").style.width =
      `${body.blue_win_percent}%`;
    document.querySelector("#red-bar").style.width =
      `${body.red_win_percent}%`;
    document.querySelector("#winner-badge").textContent =
      `${body.predicted_winner === "blue" ? "Blue" : "Red"} side favored`;

    const stageLabel =
      body.stage === "pre_match" ? "pre-match draft" : `${body.stage}-minute`;
    const algorithmLabel =
      body.algorithm === "logistic_regression"
        ? "Logistic Regression"
        : "Random Forest";
    document.querySelector("#user-result").textContent =
      `Your ${body.user_side} side ${stageLabel} estimate: ${body.user_win_percent.toFixed(1)}%`;
    document.querySelector("#model-accuracy").textContent =
      `${algorithmLabel} ${stageLabel} held-out accuracy: ${body.test_accuracy_percent.toFixed(1)}% (${body.test_matches.toLocaleString()} test matches).`;
    resultPanel.hidden = false;
    resultPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    showError(error.message);
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Estimate win chances";
  }
});

setPredictionStage();
loadAppData();
