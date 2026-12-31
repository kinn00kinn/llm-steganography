// The public comparison uses reviewed records. Live inference is local only.
const byId = id => document.getElementById(id);
const modes = ["browser", "fixed", "v6"];
const labels = ["公開デモ", "固定候補", "Qwen3 v6"];
const count = value => value.toLocaleString("ja-JP");
const ok = row => row.status === "verified";
function node(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}

function results(trial) {
  const records = modes.map(mode => trial[mode]);
  const [web, fixed, model] = records;
  const raw = new TextEncoder().encode(trial.text).length;
  const compressed = fixed.bits / 8 - 30;
  const saved = (1 - compressed / raw) * 100;
  byId("sample-text").textContent = trial.text;
  byId("storage").textContent = `ローカルの2方式では、原文を UTF-8 の ${raw} バイトから ${compressed} バイトに圧縮しました（${saved.toFixed(1)}%削減）。暗号化に必要な30バイトを加え、${count(fixed.bits)}ビットを運びます。`;
  byId("results-body").replaceChildren();
  const metrics = [
    ["送信字数", r => ok(r) ? count(r.characters) + "字" : "—"],
    ["送信数", r => ok(r) ? r.outgoing + "通" : "—"],
    ["搬送量", r => count(r.bits) + " bit"],
    ["1字あたり", r => ok(r) ? (r.bits / r.characters).toFixed(2) + " bit" : "—"],
    ["所要時間", r => r.seconds.toFixed(r.seconds < 1 ? 3 : 1) + "秒"],
    ["復号", r => ok(r) ? "一致" : r.status === "capacity" ? "上限到達" : "未確認"],
    ["拒否試験", r => ok(r) ? r.rejection_checks + " / 4" : "未実施"],
  ];
  for (const [name, format] of metrics) {
    const tr = document.createElement("tr");
    const th = node("th", name);
    th.scope = "row";
    tr.append(th);
    for (const r of records) tr.append(node("td", format(r)));
    byId("results-body").append(tr);
  }
  let summary = "";
  if (ok(model)) {
    const fraction = Math.abs(1 - model.characters / fixed.characters) * 100;
    summary = `同じ圧縮を使った固定候補と比べて、Qwen3 の送信字数は${fraction.toFixed(1)}%${model.characters <= fixed.characters ? "減りました" : "増えました"}。目標の400〜500字${model.characters >= 400 && model.characters <= 500 ? "に収まりました" : "の範囲外です"}。`;
  } else if (model.status === "capacity") {
    summary = `Qwen3 は生成の上限に達しました。確定したのは ${model.bits} ビットのうち ${model.settled} ビットです。会話は公開していません。`;
  } else {
    summary = "Qwen3 の復元を確認できませんでした。";
  }
  byId("summary").textContent = summary;
  byId("repeat").textContent = `固定の語句表には18場面あります。この試行では、公開デモが${Math.max(web.outgoing - 18, 0)}通、ローカルの固定候補が${Math.max(fixed.outgoing - 18, 0)}通、同じ質問を繰り返しました。`;
}

function transcript(study) {
  const mode = byId("method").value;
  const record = study.trials[0][mode];
  const prompts = study.questions[mode === "v6" ? "model" : "fixed"];
  const chat = byId("examples");
  chat.replaceChildren();
  record.messages.forEach((text, index) => {
    const answer = node("p", text);
    answer.className = "outgoing";
    chat.append(node("p", prompts[index % prompts.length]), answer);
  });
  byId("example-count").textContent = `${record.outgoing}通・${count(record.characters)}字`;
  chat.scrollTop = 0;
}

try {
  const res = await fetch("./pages/data/chat-comparison.json", { cache: "no-store" });
  if (!res.ok) throw Error("missing study");
  const study = await res.json();
  const select = byId("sample");
  for (const [i, trial] of study.trials.entries()) {
    const name = trial.sample === "tail" ? "末尾6文字" : trial.sample === "100"
      ? "先頭100文字" : trial.sample + "文字";
    select.add(new Option(name + " ／ " + trial.trial + "回目", i));
  }
  select.onchange = () => results(study.trials[Number(select.value)]);
  select.onchange();
  for (const i of [2, 1, 0]) byId("method").add(new Option(labels[i], modes[i]));
  byId("method").onchange = () => transcript(study);
  transcript(study);
  byId("notice").hidden = true;
  byId("records").hidden = false;
  byId("conversation").hidden = false;
} catch {
  byId("notice").textContent = "比較データを取得できませんでした。再読み込みしてください。";
}

function renderBatch(batch) {
  const cast = batch.profile === "qwen3-cast-chat-v1";
  const winner = batch.attempts[batch.selected - 1];
  const seconds = batch.search_seconds ?? batch.attempts.reduce((s, r) => s + r.seconds, 0);
  const result = "採用した" + batch.selected + "案目は" + winner.characters + "字・"
    + winner.outgoing + "通。1字あたり" + (batch.bits / winner.characters).toFixed(2)
    + "ビット。全案の生成と検証に" + seconds.toFixed(1) + "秒かかりました。";
  byId("batch-status").textContent = result + (cast
    ? "1通ずつ抜いた" + batch.recovered + "通りすべてで復元できました。"
    : "上限に達した案は復号を試していません。");
  byId("batch-results").replaceChildren(...batch.attempts.map((r, i) => {
    const tr = document.createElement("tr");
    const th = node("th", (i + 1) + (batch.selected === i + 1 ? " 採用" : ""));
    th.scope = "row";
    tr.append(th, node("td", ok(r) ? r.characters + "字・" + r.outgoing + "通" : "上限到達"),
      node("td", ok(r) ? r.defects + "件" : "—"), node("td", ok(r) ? "一致" : "未実施"));
    return tr;
  }));
}

try {
  const res = await fetch("./pages/data/chat-selection.json", { cache: "no-store" });
  if (!res.ok) throw Error("missing records");
  const data = await res.json();
  const batches = [...data.cast, data.kamakura];
  const select = byId("batch");
  const counts = new Map();
  for (const [i, r] of batches.entries()) {
    const scene = i === data.cast.length ? "鎌倉旅行" : "名前の相談";
    const label = scene + "・" + (r.sample === "tail" ? "末尾6" : r.sample) + "文字";
    counts.set(label, (counts.get(label) ?? 0) + 1);
    select.add(new Option(label + " ／ " + counts.get(label) + "回目", i));
  }
  select.onchange = () => renderBatch(batches[Number(select.value)]);
  select.onchange();
  select.disabled = false;
} catch {
  byId("batch-status").textContent = "候補の記録を読み込めませんでした。";
}
