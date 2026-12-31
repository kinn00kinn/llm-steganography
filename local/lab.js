"use strict";

const el = id => document.getElementById(id);
const settings = el("settings");
const statusLine = el("progress");
const run = el("run");
const thread = el("thread");
const welcome = thread.cloneNode(true);
const conditions = {
  cast: "漫画の登場人物の名前を出し合います。Qwen3 と語彙表で8案を作り、どの1通を抜いても復元できた会話から選びます。100文字で試せます。",
  select: "Qwen3 で鎌倉旅行の会話を3回生成します。毎回モデルを再起動して復号するため、数分かかります。1通でも欠けると復元できません。",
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
    ? "土曜、どっか行かない？" : el("version").value === "cast"
    ? "学園ものの漫画、放送部の部長は行動派の女の子でどう？名前案ほしい！"
    : "土曜日、鎌倉に遊びに行かない？";
  el("topic").textContent = el("version").value === "cast" ? "名前の相談" : "土曜の予定";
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
  const cast = m.profile === "qwen3-cast-chat-v1";
  const needed = fixed || cast || m.profile.endsWith("-v6") ? 4 : 3;
  if (cast && m.recovered !== turns.length) throw Error("incomplete recovery");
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
    ...(cast ? [["1通抜いて復元", m.recovered + " / " + m.outgoing + " か所"]]
      : [["感嘆符で終わる返信", turns.filter(([, text]) => text.endsWith("！")).length + " 通"]]),
    ["送信文字数", m.characters + " 字"],
    ["送信1字あたり", (m.bits / m.characters).toFixed(2) + " ビット"],
    ["目標の400〜500字", m.characters > 500 ? "上限を" + (m.characters - 500) + "字超過"
      : m.characters >= 400 ? "範囲内" : "下限より" + (400 - m.characters) + "字短い"],
    ...(m.attempts ? [["全候補の生成と検証", m.search_seconds + " 秒"]]
      : [["生成", m.sender_seconds + " 秒"], ["復号と拒否試験", m.receiver_seconds + " 秒"]]),
  ]) {
    const row = document.createElement("div");
    row.append(line("dt", name), line("dd", value));
    metrics.append(row);
  }
  el("search").hidden = !m.attempts;
  if (m.attempts) {
    el("picked").textContent = m.attempts.length + "案のうち、" + m.selected + "案目を採用";
    el("attempts").replaceChildren(...m.attempts.map((r, i) => line("li",
      (i + 1 === m.selected ? "採用　" : "") + (r.status === "verified"
        ? r.characters + "字・" + r.outgoing + "通　重複など " + r.defects + "件"
        : r.status === "capacity" ? "生成上限に到達" : "検証に失敗"))));
  }
  el("checks").textContent = cast
    ? "各返信を1通ずつ抜き、位置を知らせずに復元しました。別の鍵、順序の交換、冒頭1文字の変更、先頭2通の欠落は拒否しました。"
    : "別の鍵、最後の1通の欠落、先頭2通の交換" +
    (needed === 4 ? "、冒頭の1文字の変更" : "") + "をすべて拒否しました。";
  el("topic").textContent = fixed ? "固定候補 ／ パン屋巡り"
    : cast ? "名前の相談 ／ Qwen3 と語彙表" : "Qwen3 ／ 鎌倉旅行";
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
  el("topic").textContent = el("version").value === "cast" ? "名前の相談" : "土曜の予定";
  el("attempts").replaceChildren();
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
    : "実験条件を選ぶと、生成方法と検証内容が表示されます。");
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
