const get = id => document.getElementById(id);
const modes = ["neutral", "sampled", "embedded"];
const names = ["元の確率で抽選", "短い候補を優先", "同じ規則で埋め込み"];
let rows;
let answers;
let sequence;
let current = 0;
let completed = [];

function shuffled(values) {
  const order = [...values];
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function ready(answer) {
  return answer.scores.every(pair => pair.every(Boolean));
}

function controls() {
  get("previous").disabled = current === 0;
  get("next").disabled = !ready(answers[current]) || current === rows.length - 1;
  get("finish").disabled = !ready(answers[current]);
}

function show() {
  const index = sequence[current];
  const row = rows[index];
  get("progress").textContent = `第 ${current + 1} 問 ／ 全 ${rows.length} 問`;
  get("history").replaceChildren();
  for (const prev of rows.slice(index - Math.min(3, row.turn - 1), index)) {
    get("history").append(element("p", "相手　" + prev.question),
      element("p", "自分　" + prev.embedded.reply));
  }
  get("question").textContent = "相手　" + row.question;
  const { order, scores } = answers[current];
  get("answers").replaceChildren();
  order.forEach((mode, i) => {
    const field = document.createElement("fieldset");
    field.append(element("legend", `返事 ${i + 1}　${row[mode].reply}`));
    ["自然さ", "適切さ"].forEach((label, j) => {
      const wrapper = element("label", label);
      const select = document.createElement("select");
      for (let k = 0; k <= 5; k++) {
        select.add(new Option(k || "選択", k));
      }
      select.value = scores[i][j];
      select.addEventListener("change", () => {
        scores[i][j] = Number(select.value);
        controls();
      });
      wrapper.append(select);
      field.append(wrapper);
    });
    get("answers").append(field);
  });
  controls();
}

function move(step) {
  current += step;
  show();
  get("progress").focus();
}

function finish() {
  completed = answers.filter(ready);
  get("task").hidden = true;
  get("progress").textContent = completed.length + "問の平均（各5点満点）";
  const means = modes.map((mode, i) => {
    const values = completed.map(item => item.scores[item.order.indexOf(mode)]);
    const [language, fit] = [0, 1].map(j =>
      values.reduce((total, value) => total + value[j], 0) / values.length);
    get("summary").append(element("p",
      `${names[i]}　自然さ ${language.toFixed(2)}　適切さ ${fit.toFixed(2)}`));
    return language;
  });
  get("summary").append(element("p",
    `自然さの平均点の差　候補の重み付け ${(means[1] - means[0]).toFixed(2)} 点 ／ 埋め込み ${(means[2] - means[1]).toFixed(2)} 点`));
  const link = element("a", "条件の詳細と予備評価を見る");
  link.href = "./#evaluation";
  get("summary").append(link);
  get("progress").focus();
}

get("save").addEventListener("click", () => {
  const result = { study: "qwen3-v4-replies-1", completed, notes: get("notes").value };
  const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "reply-review.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
});
get("save").disabled = false;
get("next").addEventListener("click", () => move(1));
get("previous").addEventListener("click", () => move(-1));
get("finish").addEventListener("click", finish);

try {
  const response = await fetch("./pages/data/reply-study.json");
  if (!response.ok) throw new Error("study unavailable");
  rows = (await response.json()).replies;
  sequence = shuffled(rows.keys());
  answers = sequence.map(index => ({
    thread: rows[index].thread, turn: rows[index].turn,
    order: shuffled(modes), scores: modes.map(() => [0, 0]),
  }));
  show();
  get("task").hidden = false;
} catch {
  get("progress").textContent = "会話を読み込めませんでした。再読み込みしてください。";
}
