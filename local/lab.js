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
const original = el("original");
const decoder = el("decoder");
const receiveStatus = el("receive-progress");
let samples = {};
let downloads = [];
let running = "";
let ready = false;
let active = null;

function assetsHint(version) {
  if (version === "fixed") return "モデルをダウンロードせずに試せます。";
  if (!downloads.length) return "このPCのモデルと推論用ファイルを照合します。";
  return "実行時に取得します。 " +
    downloads.map(item => item.name + " 約" + (item.bytes / 1e9).toFixed(1) + " GB").join("、");
}

function sync() {
  const count = Array.from(original.value.normalize("NFC")).length;
  const version = el("version").value;
  el("length").textContent = count + " / 100 文字" + (count > 100 ? "　短くしてください" : "");
  el("length").className = count > 100 ? "error" : "";
  el("condition").textContent = conditions[version];
  el("assets").textContent = assetsHint(version);
  el("receive-assets").textContent = assetsHint(decoder.value);
  el("repair-option").hidden = decoder.value !== "cast";
  if (decoder.value !== "cast") el("recover").checked = false;
  settings.disabled = el("receiver").disabled = !ready || Boolean(running);
  run.disabled = !count || count > 100;
  el("decode").disabled = !el("chat-file").files.length || !el("key-file").files.length;
  el("check").disabled = el("decode").disabled || el("recover").checked;
  for (const id of ["clear", "write-mode", "read-mode"]) el(id).disabled = Boolean(running);
  const label = version !== "fixed" && downloads.length ? "取得して会話を作る" : "会話を作る";
  run.textContent = running === "encode" ? "処理中…" : label;
  el("decode").textContent = running === "decode" ? "処理中…" : "メモを復元";
  el("check").textContent = running === "check" ? "検査中…" : "耐性テスト";
}

function switchPanel(receive) {
  el("write-mode").setAttribute("aria-pressed", String(!receive));
  el("read-mode").setAttribute("aria-pressed", String(receive));
  el("send-panel").hidden = receive;
  el("receive-panel").hidden = !receive;
}
el("write-mode").onclick = () => switchPanel(false);
el("read-mode").onclick = () => switchPanel(true);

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
  if (!result.key || !result.version) throw Error("missing export");
  if (!result.fileName) {
    const id = crypto.randomUUID().slice(0, 8);
    result.fileName = "chat-" + result.version + "-" + id;
  }
  active = result;
  el("downloads").hidden = false;
  el("pair").textContent = result.fileName + "　同じ名前の2ファイルを保存してください。";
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


function resetSender() {
  active = null;
  el("downloads").hidden = el("export").hidden = el("outcome").hidden = true;
  el("pair").textContent = el("lines").value = el("copied").textContent = "";
  el("toggle").onclick = null;
  el("attempts").replaceChildren();
  el("metrics").replaceChildren();
  for (const id of ["restored", "checks", "difference", "picked"]) el(id).textContent = "";
  const version = el("version").value;
  el("topic").textContent = version === "cast" ? "名前の相談" : "土曜の予定";
  welcome.querySelector(".incoming").textContent = version === "fixed"
    ? "土曜、どっか行かない？" : version === "cast"
    ? "学園ものの漫画、放送部の部長は行動派の女の子でどう？名前案ほしい！"
    : "土曜日、鎌倉に遊びに行かない？";
  thread.replaceChildren(...welcome.cloneNode(true).childNodes);
  statusLine.className = "";
  statusLine.textContent = "日本語、英数字、絵文字や改行も使えます。字数はNFC正規化後に数えます。";
}

function resetReceiver() {
  el("damage").hidden = true;
  el("damage").open = false;
  el("damage-rows").replaceChildren();
  el("received").textContent = "";
  el("save-memo").hidden = true;
  el("receive-note").textContent = "認証に成功すると、ここに原文を表示します。鍵とファイルはこのPCで処理します。";
  receiveStatus.className = "";
  receiveStatus.textContent = "同じ組の .txt と .key を選んでください。";
}

function clearAll() {
  original.value = "";
  el("sample").value = "custom";
  el("chat-file").value = el("key-file").value = "";
  el("recover").checked = false;
  decoder.value = "cast";
  el("detected").textContent = "ファイル名から方式を選びます。名前を変更した場合は、作成時の方式を指定してください。";
  resetSender();
  resetReceiver();
  sync();
}
el("clear").onclick = clearAll;
window.addEventListener("pagehide", clearAll);
el("sample").onchange = () => {
  original.value = samples[el("sample").value] ?? "";
  resetSender();
  sync();
  original.focus();
};
original.oninput = () => {
  el("sample").value = "custom";
  resetSender();
  sync();
};
el("version").onchange = () => { resetSender(); sync(); };

function download(name, data, type) {
  const url = URL.createObjectURL(new Blob([data], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
el("save-chat").onclick = () => {
  if (active) download(active.fileName + ".txt", el("lines").value, "text/plain;charset=utf-8");
};
el("save-key").onclick = () => {
  if (active) download(active.fileName + ".key", Uint8Array.from(atob(active.key),
    c => c.charCodeAt(0)), "application/octet-stream");
};
el("save-memo").onclick = () => {
  download("memo.txt", el("received").textContent, "text/plain;charset=utf-8");
};

function selectFiles() {
  resetReceiver();
  const names = ["chat-file", "key-file"].map(id => el(id).files[0]?.name ?? "");
  const ids = names.map(name => /^chat-(fixed|cast|v[1-6])-([a-f0-9]{8})/i.exec(name));
  const match = ids[0] || ids[1];
  if (match) decoder.value = match[1].toLowerCase();
  el("detected").textContent = ids[0] && ids[1] && ids[0][0] !== ids[1][0]
    ? "ファイル名の組が違います。対応する鍵を確認してください。"
    : match ? "ファイル名から方式を選びました。"
    : "作成時と同じ方式を指定してください。";
  sync();
}
el("chat-file").onchange = el("key-file").onchange = selectFiles;
decoder.onchange = () => {
  el("detected").textContent = "作成時と同じ方式を指定してください。";
  resetReceiver();
  sync();
};
el("recover").onchange = () => { resetReceiver(); sync(); };

async function files() {
  const chat = el("chat-file").files[0];
  const key = el("key-file").files[0];
  if (!chat || !chat.size || chat.size > 32768) throw Error("会話には32 KiB以内の .txt が必要です。");
  if (!key || key.size !== 40) throw Error("保存した40バイトの .key を選んでください。");
  const encode = async file => btoa(String.fromCharCode(...new Uint8Array(await file.arrayBuffer())));
  return {
    version: decoder.value, transcript: await encode(chat), key: await encode(key),
    recover: el("recover").checked,
  };
}

async function request(path, payload, status) {
  const response = await fetch(path, {
    method: "POST", headers: { "Content-Type": "application/json", "X-Chat-Lab": "1" },
    body: JSON.stringify(payload), cache: "no-store",
  });
  if (response.status === 409) throw Error("別の処理が実行中です。終了してから再試行してください。");
  if (response.status === 400) throw Error(await response.text() || "入力を確認してください。");
  if (!response.ok) throw Error("処理を開始できませんでした。");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) throw Error("結果を受け取れませんでした。サーバーを確認してください。");
    pending += value;
    let pos;
    while ((pos = pending.indexOf("\n")) >= 0) {
      const event = JSON.parse(pending.slice(0, pos));
      pending = pending.slice(pos + 1);
      if (event.stage) status.textContent = event.stage;
      if (event.error) throw Error(event.error);
      if (event.result) return event.result;
    }
  }
}

function showReport(report) {
  const labels = {
    loss: "1通欠落（補完なし）", repair: "1通を補って復元", double: "2通欠落",
    alternative: "別の候補に置換", mixed: "欠落と置換", duplicate: "重複",
    edit: "文字の変更・削除", boundary: "返信の結合・分割", order: "順序の変更",
    format: "空白・不可視文字・時刻の挿入", key: "別の鍵",
  };
  receiveStatus.className = report.passed === report.total ? "success" : "error";
  receiveStatus.textContent = "期待どおり " + report.passed + " / " + report.total + " 件";
  const sizes = [report.outgoing + "通・" + report.characters + "文字", "暗号文と長さ情報 " + report.frame_bits + "ビット"];
  if (report.padding_bits !== null) sizes.push("端数の埋め合わせ " + report.padding_bits + "ビット");
  sizes.push(report.parity_bits
    ? "復元用に最後の1通（" + report.parity_characters + "文字・" + report.parity_bits + "ビット）"
    : "復元用の返信なし");
  el("receive-note").textContent = sizes.join("。") + "。";
  for (const [name, [passed, total]] of Object.entries(report.counts)) {
    const row = document.createElement("div");
    row.append(line("dt", labels[name]), line("dd", passed + " / " + total, passed === total ? "" : "error"));
    el("damage-rows").append(row);
  }
  el("damage").hidden = false;
}

async function processChat(receive, check = false) {
  if (running) return;
  running = check ? "check" : receive ? "decode" : "encode";
  if (receive) resetReceiver(); else resetSender();
  sync();
  const status = receive ? receiveStatus : statusLine;
  status.textContent = "準備中…";
  try {
    const payload = receive ? await files() : { text: original.value, version: el("version").value };
    const result = await request("/" + running, payload, status);
    if (payload.version !== "fixed") downloads = [];
    if (check) return showReport(result.report);
    if (receive) {
      el("received").textContent = result.restored;
      el("save-memo").hidden = false;
      el("receive-note").textContent = Array.from(result.restored).length + "文字を復元しました。";
    } else {
      showPair(result);
    }
    status.className = "success";
    status.textContent = receive ? "認証成功　ファイルから復元しました。" : "認証成功　原文と完全一致しました。";
  } catch (error) {
    status.className = "error";
    status.textContent = error instanceof TypeError || error instanceof SyntaxError
      ? "接続を確認できません。サーバーを確認して再読み込みしてください。" : error.message;
  } finally {
    running = "";
    sync();
  }
}

run.onclick = () => processChat(false);
el("decode").onclick = () => processChat(true);
el("check").onclick = () => processChat(true, true);

async function init() {
  try {
    const [examples, state] = await Promise.all([fetch("/samples"), fetch("/state")]);
    if (!examples.ok || !state.ok) throw Error("unavailable");
    samples = await examples.json();
    downloads = (await state.json()).downloads;
    for (const [key, text] of Object.entries(samples)) {
      const title = key === "100" ? "新潟・先頭100文字" : key === "tail" ? "新潟・末尾6文字"
        : key + "文字　" + text.slice(0, 6) + (text.length > 6 ? "…" : "");
      el("sample").add(new Option(title, key));
    }
    ready = true;
    clearAll();
  } catch {
    statusLine.textContent = receiveStatus.textContent = "接続に失敗しました。サーバーを確認してください。";
  }
}
init();
