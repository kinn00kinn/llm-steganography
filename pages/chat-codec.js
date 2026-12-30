// chat-v1 and chat-v2. Browser and Node run the same module. See docs/adr/006-chat-v1.md.
export const digest = "924ac365156ffc04bd9fdef6f665f8d05e2ffe19aba636652eb0ed530b38479c";
const utf8 = new TextEncoder();
const profile = utf8.encode("lsteg/chat-v1/" + digest);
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

// For the teaching view only. Reuse the actual first position's keyed order.
export async function openingChoices(master, model, version) {
  const [, steg] = await derive(master, parameters(version));
  const [order] = await ordering(steg, 1);
  return order.map(index => model[0].choices[0][index]);
}

export function parse(text, row) {
  const match = row.pattern.exec(text);
  if (!match || match[0] !== text) throw new InvalidFrame("unknown message");
  return row.choices.map((slot, i) => slot.indexOf(match[i + 1]));
}

function extract(messages, model, order) {
  if (messages.length !== model.length) throw new InvalidFrame("incomplete conversation");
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

const extended = utf8.encode("lsteg/chat-v2/" + digest);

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
    if (length > 100 || (more && length !== 100)) throw new InvalidFrame("invalid split");
    parts.push(part);
    offset += sealed.length;
    if (!more) break;
    previous = sealed.slice(-16);
  }
  if (frame.length !== offset + offset % 2 || (offset % 2 && frame[offset] !== 0))
    throw new InvalidFrame("invalid padding");
  const result = parts.join("");
  if (result !== result.normalize("NFC")) throw new InvalidFrame("non-canonical text");
  return result;
}

function rows(model, count) {
  if (count < 1 || count > 430) throw new InvalidFrame("invalid row count");
  return Array.from({ length: count }, (_, i) => model[i % model.length]);
}

function parameters(version) {
  if (version === "chat-v1") return profile;
  if (version === "chat-v2") return extended;
  throw Error("unknown protocol");
}

export async function fetchModel() {
  const url = new URL("./data/chat-v1.json?v=" + digest, import.meta.url);
  const response = await fetch(url);
  if (!response.ok) throw Error("model unavailable");
  return loadModel(await response.arrayBuffer());
}

async function fingerprint(frame) {
  return hex(await crypto.subtle.digest("SHA-256", frame));
}

async function sealShort(text, aes) {
  const bytes = utf8.encode(text);
  if (bytes.length > 8 || text.endsWith("\0")) throw Error("invalid short text");
  const raw = new Uint8Array(8);
  raw.set(bytes);
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const sealed = await crypto.subtle.encrypt(options(iv), aes, raw);
  return new Uint8Array([...iv, ...new Uint8Array(sealed)]);
}

async function openShort(frame, aes) {
  const raw = await crypto.subtle.decrypt(options(frame.slice(0, 12)), aes, frame.slice(12));
  const text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(raw).replace(/\0+$/, "");
  if (text !== text.normalize("NFC")) throw new InvalidFrame("non-canonical text");
  return text;
}

// Sample policy belongs to the caller. No original or frame is retained here.
export async function send(text, master, model, version) {
  const normalized = text.normalize("NFC");
  if (!normalized || [...normalized].length > 200 || /[\uD800-\uDFFF]/u.test(normalized))
    throw Error("invalid text");
  const [aes, steg] = await derive(master, parameters(version));
  const frame = await (version === "chat-v1" ? sealShort : sealParts)(normalized, aes);
  const messages = render(frame, rows(model, frame.length / 2), await ordering(steg, model.length * 8));
  return { messages, hash: await fingerprint(frame) };
}

export async function receive(messages, master, model, version) {
  const [aes, steg] = await derive(master, parameters(version));
  const layout = version === "chat-v1" ? model : rows(model, messages.length);
  const frame = extract(messages, layout, await ordering(steg, model.length * 8));
  const text = await (version === "chat-v1" ? openShort : openParts)(frame, aes);
  return { text, hash: await fingerprint(frame) };
}

export function isRejection(error) {
  return error instanceof InvalidFrame || error.name === "OperationError";
}
