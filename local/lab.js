"use strict";

const el = id => document.getElementById(id);
const settings = el("settings");
const statusLine = el("progress");
const run = el("run");
const thread = el("thread");
const usesModel = version => !["fixed", "phrases"].includes(version);
const conditions = {
  open: "暗号化したメモに合わせてQwen3の候補から次の語を選びます。希望は採点にだけ使うため、話題が一致しないことがあります。1案に数分かかります。復元には全文と同じモデルが必要です。",
  names: "4人ずつ名前を提案します。Qwen3は名前の候補に点を付けます。復元にモデルは不要です。1通まで補えます。",
  phrases: "モデルを使わずに名前を提案します。1通まで補えます。",
};
const original = el("original");
const receiveStatus = el("receive-progress");
let samples = {};
let downloads = [];
let running = "";
let ready = false;
let active = null;

function assetsHint(version) {
  if (!usesModel(version)) return "モデルをダウンロードせずに試せます。";
  if (!downloads.length) return "このPCのモデルと推論用ファイルを照合します。";
  return "実行時に取得します。 " +
    downloads.map(item => item.name + " 約" + (item.bytes / 1e9).toFixed(1) + " GB").join("、");
}

function sync() {
  const count = Array.from(original.value.normalize("NFC")).length;
  const version = el("version").value;
  el("length").textContent = count + " / 100 文字" + (count > 100 ? "　短くしてください" : "");
  el("length").className = count > 100 ? "error" : "";
  el("preference-field").hidden = version === "phrases";
  el("preference").placeholder = version === "open" ? "例　休日に友達と遊んだ話" : "例　美術部の新入生の名前";
  el("condition").textContent = conditions[version];
  el("assets").textContent = assetsHint(version);
  el("receive-assets").textContent = downloads.length
    ? "モデルを使う会話に限り、" + assetsHint("auto") : "";
  settings.disabled = el("receiver").disabled = !ready || Boolean(running);
  run.disabled = !count || count > 100;
  el("decode").disabled = !el("chat-file").files.length || !el("key-file").files.length;
  el("check").disabled = el("decode").disabled || el("recover").checked;
  for (const id of ["clear", "write-mode", "read-mode"]) el(id).disabled = Boolean(running);
  const label = usesModel(version) && downloads.length ? "取得して会話を作る" : "会話を作る";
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

function showResult(result, shared) {
  const { metrics: m, restored, turns } = result;
  const repair = m.profile === "open-phrases-v1";
  if (Boolean(result.key) === shared || !m.exact || m.rejection_checks !== 4 || turns.length !== m.outgoing ||
      (repair && m.recovered !== turns.length)) throw Error("検証結果が不完全です。");
  result.fileName = "chat-" + crypto.randomUUID().slice(0, 8);
  active = result;
  el("downloads").hidden = false;
  el("save-key").hidden = shared;
  el("pair").textContent = shared
    ? "事前に共有した鍵を使いました。会話の .txt だけを渡してください。"
    : "会話と鍵を保存し、鍵は別の経路で共有してください。再読み込みすると、保存していない鍵は失われます。";
  el("restored").textContent = restored;
  const metrics = el("metrics");
  metrics.replaceChildren();
  for (const [name, value] of [
    ["埋め込む量", m.bits + " ビット"],
    ["本文の圧縮後", (m.bits / 8 - 30) + " B ／ 元のUTF-8 " + new TextEncoder().encode(restored).length + " B"],
    ["送信数", m.outgoing + " 通"],
    ...(repair ? [["1通抜いて復元", m.recovered + " / " + m.outgoing + " か所"]] : []),
    ["送信文字数", m.characters + " 字"],
    ["送信1字あたり", (m.bits / m.characters).toFixed(2) + " ビット"],
    ["目標の400〜500字", m.characters > 500 ? "上限を" + (m.characters - 500) + "字超過"
      : m.characters >= 400 ? "範囲内" : "下限より" + (400 - m.characters) + "字短い"],
    ["全候補の生成と検証", m.search_seconds + " 秒"],
  ]) {
    const row = document.createElement("div");
    row.append(line("dt", name), line("dd", value));
    metrics.append(row);
  }
  el("search").hidden = false;
  el("picked").textContent = m.attempts.length + "案のうち、" + m.selected + "案目を採用" +
    (m.limit > m.attempts.length ? "（上限" + m.limit + "案の前に終了）" : "");
  el("attempts").replaceChildren(...m.attempts.map((r, i) => {
    if (r.status !== "verified") return line("li", r.status === "capacity" ? "生成上限に到達" : "検証に失敗");
    const score = result.version === "phrases" ? "" : "・評価 " + r.score + "点";
    return line("li", (i + 1 === m.selected ? "採用　" : "") +
      r.characters + "字・" + r.outgoing + "通　重複など " + r.defects + "件" + score);
  }));
  el("checks").textContent = "別の鍵、末尾の欠落、順序の交換、先頭文字の変更を拒否しました。" +
    (repair ? "補完を有効にすると、どの1通を抜いても復元できました。認証はメモが対象で、同じ値を表す語句の置換は検出できません。"
      : "モデルを再起動し、送信文と鍵だけで再度復元できました。");
  el("topic").textContent = formatName(result.version);
  el("export").hidden = false;
  const replies = turns.map(([, text]) => text);
  el("lines").value = replies.join("\n");
  el("copied").textContent = "";
  thread.replaceChildren(...replies.map(text => line("p", text, "outgoing")));
  thread.scrollTop = 0;
  el("outcome").hidden = false;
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
  el("attempts").replaceChildren();
  el("metrics").replaceChildren();
  for (const id of ["restored", "checks", "picked"]) el(id).textContent = "";
  el("topic").textContent = formatName(el("version").value);
  thread.replaceChildren(line("p", "復号を確認した会話がここに表示されます。", "note"));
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
  el("preference").value = el("shared-key").value = "";
  el("sample").value = "custom";
  el("chat-file").value = el("key-file").value = "";
  el("recover").checked = false;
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
el("version").onchange = () => {
  el("limit").value = el("version").value === "open" ? "4" : "16";
  resetSender(); sync();
};
el("shared-key").onchange = el("preference").oninput = el("limit").onchange = el("early").onchange = () => { resetSender(); sync(); };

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
  if (active?.key) download(active.fileName + ".key", Uint8Array.from(atob(active.key),
    c => c.charCodeAt(0)), "application/octet-stream");
};
el("save-memo").onclick = () => {
  download("memo.txt", el("received").textContent, "text/plain;charset=utf-8");
};

el("chat-file").onchange = el("key-file").onchange = () => {
  el("recover").checked = false;
  resetReceiver();
  sync();
};
el("recover").onchange = () => { resetReceiver(); sync(); };

async function encodeFile(file) {
  return btoa(String.fromCharCode(...new Uint8Array(await file.arrayBuffer())));
}

function keyFile(file) {
  if (!file || file.size !== 40) throw Error("保存した40バイトの .key を選んでください。");
  return encodeFile(file);
}

async function files() {
  const chat = el("chat-file").files[0];
  const key = el("key-file").files[0];
  if (!chat || !chat.size || chat.size > 32768) throw Error("会話には32 KiB以内の .txt が必要です。");
  return {
    transcript: await encodeFile(chat), key: await keyFile(key),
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

function formatName(version) {
  if (version === "open") return "自由文 ／ Qwen3";
  if (version === "names" || version === "phrases") return "4つの語句 ／ 台本不要";
  if (version === "fixed") return "固定候補";
  if (version === "cast") return "名前の相談";
  return "鎌倉旅行 " + version;
}

function showReport(report, version) {
  const labels = {
    loss: "1通欠落（補完なし）", repair: "1通を補って復元", double: "2通欠落",
    alternative: "別の候補に置換", mixed: "欠落と置換", duplicate: "重複",
    edit: "文字の変更・削除", boundary: "返信の結合・分割", order: "順序の変更",
    format: "空白・不可視文字・時刻の挿入", key: "別の鍵",
  };
  receiveStatus.className = report.passed === report.total ? "success" : "error";
  receiveStatus.textContent = "期待どおり " + report.passed + " / " + report.total + " 件";
  const sizes = [formatName(version) + "　" + report.outgoing + "通・" + report.characters + "文字", "暗号文と長さ情報 " + report.frame_bits + "ビット"];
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
    if (!receive) {
      const key = el("shared-key").files[0];
      if (key) payload.key = await keyFile(key);
      payload.attempts = Number(el("limit").value);
      payload.early = el("early").checked;
      if (payload.version !== "phrases") payload.topic = el("preference").value;
    }
    const result = await request("/" + running, payload, status);
    if (usesModel(receive ? result.version : payload.version)) downloads = [];
    if (check) return showReport(result.report, result.version);
    if (receive) {
      el("received").textContent = result.restored;
      el("save-memo").hidden = false;
      el("receive-note").textContent = formatName(result.version) + "　" + Array.from(result.restored).length + "文字を復元しました。";
    } else {
      showResult(result, Boolean(payload.key));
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
