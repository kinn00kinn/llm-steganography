"use strict";

const el = id => document.getElementById(id);
const settings = el("settings");
const statusLine = el("progress");
const run = el("run");
const thread = el("thread");
const welcome = thread.cloneNode(true);
const conditions = {
  fixed: "パン屋巡りの相談を18場面分の語句から作ります。モデルは不要です。v6 と同じ圧縮・暗号方式を使います。",
  v6: "鎌倉旅行の相談では、話の流れに応じて候補の確率を調整します。復号に成功したら、同じ原文を固定候補で送った場合と比べられます。",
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
  welcome.querySelector(".incoming").textContent = el("version").value === "fixed"
    ? "土曜、どっか行かない？" : "土曜日、鎌倉に遊びに行かない？";
  availability();
}

let downloads = [];
let running = false;
function availability() {
  const fixed = el("version").value === "fixed";
  const needs = downloads.map(item => item.name + " 約" + (item.bytes / 1e9).toFixed(1) + " GB");
  el("assets").textContent = fixed ? "モデルをダウンロードせずに試せます。"
    : needs.length ? "実行時に取得します。 " + needs.join("、")
    : "取得済みのモデルと推論用ファイルを確認してから実行します。";
  run.textContent = running ? "実行中…" : !fixed && needs.length ? "取得して実験を開始" : "実験を開始";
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
  const fixed = m.profile === "fixed-chat-dense-v1";
  const needed = fixed || m.profile.endsWith("-v6") ? 4 : 3;
  if (!m.exact || m.rejection_checks !== needed || turns.length !== m.outgoing) {
    throw Error("incomplete result");
  }
  el("restored").textContent = restored;
  const metrics = el("metrics");
  metrics.replaceChildren();
  for (const [name, value] of [
    ["埋め込む量", m.bits + " ビット"],
    ["従来版との差", (m.bits - m.baseline_bits) + " ビット"],
    ...(needed === 4 ? [["本文の圧縮後", (m.bits / 8 - 30) + " B ／ 元のUTF-8 " +
      new TextEncoder().encode(restored).length + " B"]] : []),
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
  el("checks").textContent = "別の鍵、最後の1通の欠落、先頭2通の交換" +
    (needed === 4 ? "、冒頭の1文字の変更" : "") + "をすべて拒否しました。";
  el("topic").textContent = fixed ? "固定候補 ／ パン屋巡り" : "Qwen3 ／ 鎌倉旅行";
  el("export").hidden = false;
  el("lines").value = turns.map(([,text]) => text).join("\n");
  el("copied").textContent = "";
  thread.replaceChildren();
  for (const [incoming, outgoing] of turns) {
    thread.append(line("p", incoming, "incoming"), line("p", outgoing, "outgoing"));
  }
  thread.scrollTop = 0;
  el("outcome").hidden = false;
}

function showPair(result) {
  showResult(result);
  el("control").hidden = !result.control;
  if (!result.control) return;
  const other = result.control;
  if (result.metrics.bits !== other.metrics.bits || result.restored !== other.restored) {
    throw Error("mismatched control");
  }
  const a = other.metrics.characters, b = result.metrics.characters;
  el("difference").textContent = "同じ原文で固定候補は" + a + "字、Qwen3 は" + b + "字。";
  let fixed = false;
  el("toggle").textContent = "固定候補の会話を見る";
  el("toggle").onclick = () => {
    fixed = !fixed;
    showResult(fixed ? other : result);
    el("toggle").textContent = fixed ? "Qwen3 の会話を見る" : "固定候補の会話を見る";
  };
}

el("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(el("lines").value);
    el("copied").textContent = "コピーしました。";
  } catch {
    el("lines").select();
    el("copied").textContent = "選択した文をコピーしてください。";
  }
};

function reset() {
  el("export").hidden = true;
  el("lines").value = "";
  el("topic").textContent = "土曜の予定";
  el("toggle").onclick = null;
  el("outcome").hidden = true;
  el("restored").textContent = "";
  el("metrics").replaceChildren();
  el("checks").textContent = "";
  thread.replaceChildren(...welcome.cloneNode(true).childNodes);
  previousResult = "";
}

function render(state) {
  const { busy, result, error, stage, sample } = state;
  downloads = state.downloads;
  running = busy;
  availability();
  settings.disabled = busy;
  if (busy || (!previousResult && (result || error))) {
    el("sample").value = sample;
    el("version").value = state.version;
    describe();
  }
  if (busy || error) reset();
  const fingerprint = JSON.stringify(result);
  if (result && fingerprint !== previousResult) {
    showPair(result);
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
