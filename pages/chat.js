// Public sample policy and presentation only. The receiver never imports this module.
import { openingChoices, digest, fetchModel, newMaster, parse, receive, send } from "./chat-codec.js?v=0e4d9cad016e";
export { loadModel, newMaster, parse } from "./chat-codec.js?v=0e4d9cad016e";

export const samples = ["南口", "17時半", "青い", "🍋"];
export const lengthSamples = [
  { label: 6, text: "ゴイゴイスー" },
  { label: 9, text: "スーを差し上げます" },
  { label: 19, text: "なんで俺がこんな暗号を解かなあかんねん" },
  { label: 39, text: "クソ！腹立つな！もうええ加減にせえよ！オレ、せめて血の通った会話がしたい！" },
  { label: 50, text: "おい、みなみかわ。ちょっと来てくれ。さっきまで喋ってた人が、また死んでんねんけど！なんなんこれ！" },
  { label: 100, text: "新潟にいくしかないってことでしょ？はい。長袖がいります。そんな暇ないです。お願いします、長袖を取りに行かせてください。そんな暇ないです、すぐに向かいましょう。じゃあユニクロ寄ってください。いやそんな暇はないです。" },
];

function generate(sample, master, model, version) {
  const allowed = version === "chat-v1" ? samples.includes(sample)
    : lengthSamples.some(item => item.text === sample);
  if (!allowed) throw Error("unknown sample");
  return send(sample, master, model, version);
}

// Preserve the two public Node test entry points.
export async function encode(sample, master, model) {
  return (await generate(sample, master, model, "chat-v1")).messages;
}

export async function decode(messages, master, model) {
  return (await receive(messages, master, model, "chat-v1")).text;
}

export async function encodeExample(sample, master, model) {
  return (await generate(sample, master, model, "chat-v2")).messages;
}

export async function decodeExample(messages, master, model) {
  return (await receive(messages, master, model, "chat-v2")).text;
}

async function verify(messages, master, version) {
  const url = new URL("./chat-receiver.js?v=4592a542cff5", import.meta.url);
  const worker = new Worker(url, { type: "module" });
  let timer;
  try {
    return await new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(Error("receiver timed out")), 20000);
      worker.onerror = reject;
      worker.onmessageerror = reject;
      worker.onmessage = event => resolve(event.data);
      worker.postMessage({ messages, master, version });
    });
  } finally {
    clearTimeout(timer);
    worker.terminate();
  }
}

function displayConversation(transcript, messages, model) {
  transcript.replaceChildren();
  messages.forEach((message, i) => {
    const { reply } = model[i % model.length];
    if (i % model.length === 0 && messages.length > model.length) {
      const divider = document.createElement("div");
      divider.className = "chat-block";
      divider.textContent = `会話 ${1 + i / model.length} / ${Math.ceil(messages.length / model.length)}`;
      transcript.append(divider);
    }
    for (const [side, text] of [["incoming", reply], ["outgoing", message]]) {
      const p = document.createElement("p");
      p.className = side;
      p.textContent = text;
      transcript.append(p);
    }
  });
  transcript.scrollTop = 0;
}

async function startDemo() {
  const byId = id => document.getElementById(id);
  const status = byId("chat-status");
  const transcript = byId("chat-thread");
  const select = byId("chat-sample");
  const controls = byId("chat-controls");
  const senderHash = byId("sender-hash");
  const receiverHash = byId("receiver-hash");
  const operations = ["generate", "edit", "wrong", "restore", "drop", "swap", "verify", "join"];
  let model, session;

  // Fault injection exclusively changes the input, never the reported outcome.
  function simulate(action) {
    displayConversation(transcript, session.messages, model);
    const nodes = transcript.querySelectorAll(".outgoing");
    if (action === "edit") {
      const [id] = parse(nodes[0].textContent, model[0]);
      const slot = model[0].choices[0];
      nodes[0].textContent = slot[(id + 1) % 4] + nodes[0].textContent.slice(slot[id].length);
      nodes[0].classList.add("altered");
    } else if (action === "drop") {
      nodes[0].remove();
    } else if (action === "join") {
      nodes[0].textContent += nodes[1].textContent;
      nodes[0].classList.add("altered");
      nodes[1].remove();
    } else if (action === "swap") {
      const first = nodes[0].textContent;
      nodes[0].textContent = nodes[1].textContent;
      nodes[1].textContent = first;
      nodes[0].classList.add("altered");
      nodes[1].classList.add("altered");
    }
  }

  async function run(action) {
    controls.disabled = true;
    delete status.dataset.state;
    status.textContent = "検証中…";
    receiverHash.textContent = "未確認";
    byId("chat-lines").value = "";
    byId("chat-time").textContent = "—";
    try {
      if (action === "generate") {
        session = null;
        transcript.replaceChildren();
        senderHash.textContent = "未生成";
        byId("chat-count").textContent = "";
        const master = newMaster();
        const source = select.value;
        const version = samples.includes(source) ? "chat-v1" : "chat-v2";
        byId("chat-source").textContent = source;
        byId("chat-version").textContent = version;
        const sent = await generate(source, master, model, version);
        session = { master, source, version, ...sent };
        const choices = await openingChoices(master, model, version);
        const [first] = parse(sent.messages[0], model[0]);
        const original = model[0].choices[0][first];
        byId("chat-bits").replaceChildren(...choices.map((word, i) => {
          const item = document.createElement(original === word ? "strong" : "span");
          item.textContent = i.toString(2).padStart(2, "0") + " → " + word;
          return item;
        }));
        senderHash.textContent = sent.hash;
      }
      if (action !== "verify") simulate(action);
      const messages = Array.from(transcript.querySelectorAll(".outgoing"), p => p.textContent);
      byId("chat-lines").value = messages.join("\n");
      const count = [...messages.join("")].length;
      byId("chat-count").textContent = `送信${messages.length}通・計${count}字 ／ ${messages.length * 16}ビット分`;
      const started = performance.now();
      const receipt = await verify(messages, action === "wrong" ? newMaster() : session.master, session.version);
      byId("chat-time").textContent = `${(performance.now() - started).toFixed(1)} ms`;
      if (receipt.status === "rejected") {
        status.dataset.state = "error";
        status.textContent = "復元を拒否しました。「元に戻す」で元の文と鍵を試せます。";
        return;
      }
      if (receipt.status !== "verified") throw Error("receiver unavailable");
      receiverHash.textContent = receipt.hash;
      status.textContent = receipt.hash === session.hash && receipt.text === session.source
        ? `認証成功　「${receipt.text}」を復元。原文と完全一致しました。`
        : "検証失敗　認証後の照合で不一致がありました。";
    } catch {
      status.dataset.state = "error";
      status.textContent = "計算を完了できませんでした。接続とブラウザの対応状況を確認してください。";
    } finally {
      for (const op of operations) byId("chat-" + op).disabled = op !== "generate" && !session;
      controls.disabled = false;
    }
  }

  if (!crypto.subtle || !window.Worker) {
    status.textContent = "HTTPS で開き、Web Crypto と Web Worker 対応のブラウザでお試しください。";
    return;
  }
  try {
    model = await fetchModel();
    byId("chat-model").textContent = digest;
  } catch {
    status.textContent = "会話モデルを確認できません。ページを再読み込みしてください。";
    return;
  }
  for (const {text} of lengthSamples) {
    const actual = [...text.normalize("NFC")].length;
    const name = actual > 100 ? "106字（100字＋6字）" : actual + "字";
    select.add(new Option(name + "・" + text.slice(0, 8) + (actual > 8 ? "…" : ""), text));
  }
  select.add(new Option("短文の基準例（南口）", "南口"));
  select.onchange = () => run("generate");
  for (const op of operations) byId("chat-" + op).onclick = () => run(op);
  await run("generate");
}

if (typeof document !== "undefined") startDemo();
