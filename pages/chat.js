// chat-v1 and chat-v2. Browser and Node run the same module. See docs/adr/006-chat-v1.md.
const digest = "924ac365156ffc04bd9fdef6f665f8d05e2ffe19aba636652eb0ed530b38479c";
const utf8 = new TextEncoder();
const profile = utf8.encode("lsteg/chat-v1/" + digest);
export const samples = ["南口", "17時半", "青い", "🍋"];
const hex = data => Array.from(new Uint8Array(data), x => x.toString(16).padStart(2, "0")).join("");

export async function loadModel(bytes) {
  if (hex(await crypto.subtle.digest("SHA-256", bytes)) !== digest) throw Error("model revision");
  return JSON.parse(new TextDecoder().decode(bytes)).map(([reply, ...slots]) => {
    const choices = slots.map(slot => slot.split("|"));
    // The pinned vocabulary contains no regexp metacharacters. The complete
    // sentence disambiguates shared prefixes (パン屋 / パン屋さん).
    const pattern = new RegExp("^" + choices.map(slot => "(" + slot.join("|") + ")").join("") + "$");
    return { reply, choices, pattern };
  });
}

export function newMaster() {
  return crypto.getRandomValues(new Uint8Array(32));
}

async function derive(master, salt = profile) {
  if (master.byteLength !== 32) throw Error("key length");
  const source = await crypto.subtle.importKey("raw", master, "HKDF", false, ["deriveKey"]);
  const key = (purpose, algorithm, uses) => crypto.subtle.deriveKey(
    { name: "HKDF", hash: "SHA-256", salt, info: utf8.encode(purpose) },
    source, algorithm, false, uses,
  );
  return Promise.all([
    key("encryption", { name: "AES-GCM", length: 256 }, ["encrypt", "decrypt"]),
    key("steganography", { name: "HMAC", hash: "SHA-256", length: 256 }, ["sign"]),
  ]);
}

// Same as lsteg.steg.mapping with fixed position and empty context.
async function ordering(key, count) {
  const domain = utf8.encode("llm-steganography/v1/candidate-mapping");
  const context = new Uint8Array(await crypto.subtle.digest("SHA-256", new Uint8Array(8)));
  return Promise.all(Array.from({ length: count }, async (_, position) => {
    const ranks = await Promise.all([0, 1, 2, 3].map(async id => {
      const msg = new Uint8Array([...domain, 1, ...new Uint8Array(8), ...context, 0, 0, 0, id]);
      new DataView(msg.buffer).setUint32(domain.length + 5, position);
      return { id, rank: hex(await crypto.subtle.sign("HMAC", key, msg)) };
    }));
    return ranks.sort((a, b) => a.rank < b.rank ? -1 : a.rank > b.rank ? 1 : a.id - b.id)
      .map(item => item.id);
  }));
}

function options(iv, additionalData = profile) {
  return { name: "AES-GCM", iv, additionalData, tagLength: 128 };
}

// Uniform four-way integer Range Coding settles two bits per symbol, MSB first.
function render(frame, model, order) {
  return model.map(({ choices }, row) => choices.map((slot, i) => {
    const position = row * 8 + i;
    const bits = (frame[position >> 2] >> (6 - 2 * (position % 4))) & 3;
    return slot[order[position % order.length][bits]];
  }).join(""));
}

export function parse(text, row) {
  const match = row.pattern.exec(text);
  if (!match || match[0] !== text) throw Error("unknown message");
  return row.choices.map((slot, i) => slot.indexOf(match[i + 1]));
}

function extract(messages, model, order) {
  if (messages.length !== model.length) throw Error("incomplete conversation");
  const frame = new Uint8Array(model.length * 2);
  for (const [row, message] of messages.entries()) {
    const ids = parse(message, model[row]);
    ids.forEach((id, i) => {
      const pos = row * 8 + i;
      frame[pos >> 2] |= order[pos % order.length].indexOf(id) << (6 - 2 * (pos % 4));
    });
  }
  return frame;
}

export async function encode(sample, master, model) {
  if (!samples.includes(sample)) throw Error("unknown sample");
  const raw = new Uint8Array(8);
  raw.set(utf8.encode(sample.normalize("NFC")));
  const [aes, steg] = await derive(master);
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const sealed = await crypto.subtle.encrypt(options(iv), aes, raw);
  return render(new Uint8Array([...iv, ...new Uint8Array(sealed)]), model,
    await ordering(steg, model.length * 8));
}

// No access to the original sample or the encoder's frame.
export async function decode(messages, master, model) {
  const [aes, steg] = await derive(master);
  const frame = extract(messages, model, await ordering(steg, model.length * 8));
  const raw = await crypto.subtle.decrypt(options(frame.slice(0, 12)), aes, frame.slice(12));
  const value = new TextDecoder("utf-8", { fatal: true }).decode(raw).replace(/\0+$/, "");
  if (!samples.includes(value)) throw Error("unknown sample");
  return value;
}

export const lengthSamples = [
  { label: 6, text: "ゴイゴイスー" },
  { label: 9, text: "スーを差し上げます" },
  { label: 19, text: "なんで俺がこんな暗号を解かなあかんねん" },
  { label: 39, text: "クソ！腹立つな！もうええ加減にせえよ！オレ、せめて血の通った会話がしたい！" },
  { label: 50, text: "おい、みなみかわ。ちょっと来てくれ。さっきまで喋ってた人が、また死んでんねんけど！なんなんこれ！" },
  { label: 100, text: "新潟にいくしかないってことでしょ？はい。長袖がいります。そんな暇ないです。お願いします、長袖を取りに行かせてください。そんな暇ないです、すぐに向かいましょう。じゃあユニクロ寄ってください。いやそんな暇はないです。" },
];
const extended = utf8.encode("lsteg/chat-v2/" + digest);
const isExample = value => lengthSamples.some(item => item.text === value);

// chat-v2 uses the same 18-row model for successive capacity tests. Each
// independently authenticated part stays within the 100-code-point limit.
async function sealParts(sample, aes) {
  const chars = [...sample.normalize("NFC")];
  const frame = [];
  let previous = [];
  for (let start = 0; start < chars.length; start += 100) {
    const raw = utf8.encode(chars.slice(start, start + 100).join(""));
    const more = start + 100 < chars.length;
    const header = [(more ? 128 : 0) | (raw.length >> 8), raw.length & 255];
    const iv = crypto.getRandomValues(new Uint8Array(12));
    if (start && iv.every((b, i) => b === frame[i])) throw Error("duplicate nonce");
    const aad = new Uint8Array([...extended, ...previous, ...header]);
    const sealed = new Uint8Array(await crypto.subtle.encrypt(options(iv, aad), aes, raw));
    frame.push(...iv, ...header, ...sealed);
    previous = sealed.slice(-16);
  }
  if (frame.length % 2) frame.push(0);
  return new Uint8Array(frame);
}

class InvalidFrame extends Error {}

async function openParts(frame, aes) {
  const parts = [];
  let previous = [];
  let offset = 0;
  for (;;) {
    const iv = frame.slice(offset, offset + 12);
    const header = frame.slice(offset + 12, offset + 14);
    const more = Boolean(header[0] & 128);
    const size = ((header[0] & 127) << 8) | header[1];
    offset += 14;
    if (!size || size > 400 || offset + size + 16 > frame.length || parts.length >= 2)
      throw new InvalidFrame("invalid part");
    const sealed = frame.slice(offset, offset + size + 16);
    const aad = new Uint8Array([...extended, ...previous, ...header]);
    const raw = await crypto.subtle.decrypt(options(iv, aad), aes, sealed);
    const part = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(raw);
    const length = [...part].length;
    if (length > 100 || (more && length !== 100)) throw Error("invalid split");
    parts.push(part);
    offset += sealed.length;
    if (!more) break;
    previous = sealed.slice(-16);
  }
  if (frame.length !== offset + offset % 2 || (offset % 2 && frame[offset] !== 0))
    throw Error("invalid padding");
  const result = parts.join("");
  if (!isExample(result)) throw Error("unknown sample");
  return result;
}

function rows(model, count) {
  if (count < 1 || count > 430) throw Error("invalid row count");
  return Array.from({ length: count }, (_, i) => model[i % model.length]);
}

export async function encodeExample(sample, master, model) {
  if (!isExample(sample)) throw Error("unknown sample");
  const [aes, steg] = await derive(master, extended);
  const frame = await sealParts(sample, aes);
  return render(frame, rows(model, frame.length / 2), await ordering(steg, model.length * 8));
}

export async function decodeExample(messages, master, model) {
  const [aes, steg] = await derive(master, extended);
  const frame = extract(messages, rows(model, messages.length), await ordering(steg, model.length * 8));
  return openParts(frame, aes);
}

async function startDemo() {
  const byId = id => document.getElementById(id);
  const status = byId("chat-status");
  const transcript = byId("chat-thread");
  const select = byId("chat-sample");
  const controls = byId("chat-controls");
  const generate = byId("chat-generate");
  const edit = byId("chat-edit");
  const wrong = byId("chat-wrong");
  const restore = byId("chat-restore");
  let master, model, original;
  const sent = () => Array.from(transcript.querySelectorAll(".outgoing"), p => p.textContent);

  async function run(action) {
    controls.disabled = true;
    status.textContent = "検証中…";
    const long = isExample(select.value);
    try {
      if (action === generate) {
        original = null;
        transcript.replaceChildren();
        byId("chat-count").textContent = "";
        master = newMaster();
        byId("chat-source").textContent = select.value;
        original = await (long ? encodeExample : encode)(select.value, master, model);
        original.forEach((message, i) => {
          const { reply } = model[i % model.length];
          if (i % model.length === 0 && long) {
            const divider = document.createElement("div");
            divider.className = "chat-block";
            divider.textContent = `会話 ${1 + i / model.length} / ${Math.ceil(original.length / model.length)}`;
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
      const first = transcript.querySelector(".outgoing");
      first.textContent = original[0];
      if (action === edit) {
        const [id] = parse(original[0], model[0]);
        const slot = model[0].choices[0];
        first.textContent = slot[(id + 1) % 4] + original[0].slice(slot[id].length);
        transcript.scrollTop = 0;
      }
      first.classList.toggle("altered", action === edit);
      const messages = sent();
      const count = [...messages.join("")].length;
      byId("chat-count").textContent = `送信${messages.length}通・計${count}字 ／ 搬送${messages.length * 16}ビット`
        + (count > 500 ? `（目標上限を${count - 500}字超過）` : "（目標400〜500字）");
      const restored = await (long ? decodeExample : decode)(messages, action === wrong ? newMaster() : master, model);
      status.textContent = restored === select.value && action !== wrong && action !== edit
        ? `認証成功　「${restored}」を復元。原文と完全一致しました。`
        : "検証失敗　期待した結果と異なります。";
    } catch (error) {
      const rejected = (error.name === "OperationError" || error instanceof InvalidFrame)
        && (action === edit || action === wrong);
      status.textContent = rejected
        ? (action === edit ? "先頭の言い回しを変更" : "別の鍵で試行") + "。有効なデータを確認できず、復元を拒否しました。"
        : "検証を完了できませんでした。もう一度生成してください。";
    } finally {
      edit.disabled = wrong.disabled = restore.disabled = !original;
      controls.disabled = false;
    }
  }

  if (!crypto.subtle) {
    status.textContent = "HTTPS で開き、Web Crypto 対応のブラウザでお試しください。";
    return;
  }
  try {
    const response = await fetch("./pages/data/chat-v1.json?v=" + digest);
    if (!response.ok) throw Error("model unavailable");
    model = await loadModel(await response.arrayBuffer());
  } catch {
    status.textContent = "会話モデルを確認できません。ページを再読み込みしてください。";
    return;
  }
  for (const {label, text} of lengthSamples) {
    const actual = [...text.normalize("NFC")].length;
    const note = actual === label ? "" : `（実測${actual}字${actual > 100 ? "・100＋6" : ""}）`;
    select.add(new Option(`${label}字${note}`, text));
  }
  select.add(new Option("短文の基準例（南口）", "南口"));
  select.onchange = () => run(generate);
  for (const button of [generate, edit, wrong, restore]) button.onclick = () => run(button);
  await run(generate);
}

if (typeof document !== "undefined") startDemo();
