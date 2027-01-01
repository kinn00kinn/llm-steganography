import { showPair } from "./transcripts.js?v=40057db02ee0";

const RESULTS_URL = "./pages/data/phase-results.json";
const byId = id => document.getElementById(id);

function setupLesson() {
  const options = document.querySelectorAll(".interval button");
  options.forEach((button, index) => {
    button.onclick = () => {
      for (const option of options) option.setAttribute("aria-pressed", String(option === button));
      const word = button.querySelector("b").textContent;
      byId("word").textContent = word;
      byId("ending").textContent = button.dataset.end;
      const bits = document.querySelectorAll(".prefixes span")[index].textContent;
      const result = document.createElement("b");
      result.textContent = bits;
      document.querySelector(".reading").replaceChildren("「" + word + "」を読むと、先頭のビットは ", result);
    };
  });
}

function phaseRow(phase) {
  const labels = { completed: "完了", next: "次に検証", research: "先行試作", planned: "予定" };
  const row = document.createElement("details");
  const title = document.createElement("summary");
  title.textContent = "Phase " + phase.id + "　" + phase.name + "（" + labels[phase.status] + "）";
  const summary = document.createElement("p");
  summary.textContent = phase.summary;
  const criterion = document.createElement("p");
  criterion.textContent = "完了条件　" + phase.exit_criterion;
  row.append(title, summary, criterion);
  const links = document.createElement("div");
  links.className = "resources";
  for (const {label, url} of phase.artifacts) {
    const link = document.createElement("a");
    link.textContent = label + " ↗";
    link.href = url;
    links.append(link);
  }
  if (links.childElementCount) row.append(links);
  return row;
}

async function loadPhases() {
  const list = byId("phase-list");
  try {
    const response = await fetch(RESULTS_URL, { cache: "no-store" });
    if (!response.ok) throw Error("missing phases");
    const {phases} = await response.json();
    list.replaceChildren(...phases.map(phaseRow));
  } catch {
    list.textContent = "工程を読み込めませんでした。下のロードマップをご覧ください。";
  }
}

async function loadPair() {
  const pair = byId("conversation");
  try {
    const response = await fetch("./pages/data/chat-comparison.json");
    if (!response.ok) throw Error("missing study");
    showPair(pair, await response.json());
  } catch {
    pair.textContent = "送信文を読み込めませんでした。再読み込みしてください。";
  }
}

function revealFragment() {
  const id = location.hash.slice(1);
  const target = byId(id);
  if (!target && ["brief-chat", "long-chat", "qwen3-chat", "pilot", "entropy", "character-rate", "kamakura"].includes(id)) {
    location.replace("./records.html#" + id);
  } else if (id === "local-chat") {
    location.replace("./model.html");
  } else if (target) {
    for (let el = target.closest("details"); el; el = el.parentElement.closest("details")) {
      el.open = true;
    }
    target.scrollIntoView();
  }
}

if (byId("phase-list")) {
  setupLesson();
  loadPhases();
  loadPair();
}
window.addEventListener("hashchange", revealFragment);
revealFragment();
