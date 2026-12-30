"use strict";

const el = id => document.getElementById(id);
const settings = el("settings");
const statusLine = el("progress");
const run = el("run");
const thread = el("thread");
const welcome = thread.cloneNode(true);
const conditions = {
  v1: "従来の文字表現、温度1.21。比較用に残しています。",
  v2: "日本語に合わせて圧縮し、温度1.21で候補に重みを付けます。",
  v3: "v2 と同じ圧縮で、温度だけを1.60に上げます。低確率の語が増え、不自然な返信になることがあります。",
  v4: "鎌倉駅での集合を前提に、短い候補を優先します。温度は1.82。低確率の語も選ばれる実験用の設定です。",
  v5: "短い候補を優先し、最有力候補と確率の差が大きな語の重みをさらに下げます。温度は2.15。落ち着いた口調を指定します。",
};
let samples;

function describe() {
  el("original").textContent = samples[el("sample").value];
  el("condition").textContent = conditions[el("version").value];
}

let previousResult = "";
let timer;

function line(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function showResult(result) {
  const { metrics: m, restored, turns } = result;
  if (!m.exact || m.rejection_checks !== 3 || turns.length !== m.outgoing) {
    throw Error("incomplete result");
  }
  el("restored").textContent = restored;
  const metrics = el("metrics");
  metrics.replaceChildren();
  for (const [name, value] of [
    ["埋め込む量", m.bits + " ビット"],
    ["従来版との差", (m.bits - m.baseline_bits) + " ビット"],
    ["送信数", m.outgoing + " 通"],
    ["感嘆符で終わる返信", turns.filter(([, text]) => text.endsWith("！")).length + " 通"],
    ["送信文字数", m.characters + " 字"],
    ["送信1字あたり", (m.bits / m.characters).toFixed(2) + " ビット"],
    ["目標の400〜500字", m.characters > 500 ? "上限を" + (m.characters - 500) + "字超過"
      : m.characters >= 400 ? "範囲内" : "下限より" + (400 - m.characters) + "字短い"],
    ["生成", m.sender_seconds + " 秒"],
    ["復号と拒否試験", m.receiver_seconds + " 秒"],
  ]) {
    const row = document.createElement("div");
    row.append(line("dt", name), line("dd", value));
    metrics.append(row);
  }
  el("checks").textContent = "別の鍵・最後の1通の欠落・先頭2通の交換をすべて拒否しました。";
  thread.replaceChildren();
  for (const [incoming, outgoing] of turns) {
    thread.append(line("p", incoming, "incoming"), line("p", outgoing, "outgoing"));
  }
  thread.scrollTop = 0;
  el("outcome").hidden = false;
}

function reset() {
  el("outcome").hidden = true;
  el("restored").textContent = "";
  el("metrics").replaceChildren();
  el("checks").textContent = "";
  thread.replaceChildren(...welcome.cloneNode(true).childNodes);
  previousResult = "";
}

function render(state) {
  const { busy, downloads, result, error, stage, sample } = state;
  const needs = downloads.map(item => item.name + " 約" + (item.bytes / 1e9).toFixed(1) + " GB");
  el("assets").textContent = needs.length
    ? "実行すると取得します。 " + needs.join("、")
    : "モデルと推論用ファイルを検出しました。実行時に版を照合します。";
  run.textContent = busy ? "実行中…" : needs.length ? "取得して実験を開始" : "実験を開始";
  settings.disabled = busy;
  if (busy || (!previousResult && (result || error))) {
    el("sample").value = sample;
    el("version").value = state.version;
    describe();
  }
  if (busy || error) reset();
  const fingerprint = JSON.stringify(result);
  if (result && fingerprint !== previousResult) {
    showResult(result);
    previousResult = fingerprint;
  }
  statusLine.className = error ? "error" : result ? "success" : "";
  statusLine.textContent = error || stage || (result
    ? "認証成功　原文と完全一致しました。"
    : "短文の実測は約1〜2分です。長文は時間がかかり、生成上限に達することがあります。");
}

async function update(path = "/state") {
  clearTimeout(timer);
  settings.disabled = true;
  try {
    if (!samples) {
      const response = await fetch("/samples");
      if (!response.ok) throw Error("no samples");
      samples = await response.json();
      for (const [key, text] of Object.entries(samples)) {
        const title = key === "100" ? "新潟・先頭100文字" : key === "tail" ? "新潟・末尾6文字"
          : key + "文字　" + text.slice(0, 6) + (text.length > 6 ? "…" : "");
        el("sample").add(new Option(title, key));
      }
      describe();
    }
    if (path !== "/state") {
      reset();
      const start = await fetch(path, { method: "POST", headers: { "X-Chat-Lab": "1" } });
      if (!start.ok && start.status !== 409) throw Error("start failed");
    }
    const response = await fetch("/state");
    if (!response.ok) throw Error("no state");
    const state = await response.json();
    render(state);
    if (state.busy) timer = setTimeout(() => update(), 1000);
  } catch {
    statusLine.className = "error";
    statusLine.textContent = "接続を確認できません。サーバーを確認してページを再読み込みしてください。";
  }
}

run.onclick = () => update("/run/" + el("version").value + "/" + el("sample").value);
settings.onchange = () => {
  describe();
  reset();
  statusLine.className = "";
  statusLine.textContent = "選んだ文で新しい会話を生成します。";
};
update();
