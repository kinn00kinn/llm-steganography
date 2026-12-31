import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { receive, send } from "../../pages/chat-codec.js";
import {
  decode, decodeExample, encode, encodeExample, lengthSamples, loadModel, newMaster, parse, samples,
} from "../../pages/chat.js";

const bytes = readFileSync(new URL("../../pages/data/chat-v1.json", import.meta.url));
const model = await loadModel(bytes);

test("receipt uses only the transmitted sentences, a new model instance and the key", async () => {
  const secret = "試験" + crypto.randomUUID();
  const key = newMaster();
  await assert.rejects(encodeExample(secret, key, model));
  const sent = await send(secret, key, model, "chat-v2");
  const receiver = await loadModel(bytes);
  const messages = structuredClone(sent.messages);
  const got = await receive(messages, key.slice(), receiver, "chat-v2");
  assert.equal(got.text, secret);
  assert.equal(got.hash, sent.hash);
  assert.match(got.hash, /^[0-9a-f]{64}$/);
  assert.notEqual((await send(secret, newMaster(), model, "chat-v2")).hash, sent.hash);
  await assert.rejects(receive(messages, key, receiver, "chat-v1"));
  await assert.rejects(receive(messages, key, receiver, "unknown"));
  [messages[0], messages[1]] = [messages[1], messages[0]];
  await assert.rejects(receive(messages, key, receiver, "chat-v2"));
});

test("chat-v1 pins the vocabulary and supports only synthetic examples", async () => {
  await assert.rejects(loadModel(bytes.subarray(1)));
  assert.deepEqual(samples, ["南口", "17時半", "青い", "🍋"]);
  await assert.rejects(encode("未登録", newMaster(), model));
  assert.equal(model.length, 18);
});

test("every complete sentence parses uniquely, including shared prefixes", () => {
  const lengths = new Map([[0, 1n]]);
  let distribution = lengths;
  for (const row of model) {
    assert.equal(row.choices.length, 8);
    let sentences = [""];
    for (const slot of row.choices) {
      assert.equal(slot.length, 4);
      sentences = sentences.flatMap(prefix => slot.map(word => prefix + word));
      const next = new Map();
      for (const [length, count] of distribution) {
        for (const word of slot) {
          const size = length + [...word].length;
          next.set(size, (next.get(size) ?? 0n) + count);
        }
      }
      distribution = next;
    }
    sentences.forEach((sentence, code) => {
      const decoded = parse(sentence, row).reduce((n, id) => n * 4 + id, 0);
      assert.equal(decoded, code);
    });
  }
  const sum = values => values.reduce((a, b) => a + b, 0n);
  const total = sum([...distribution.values()]);
  const within = sum([...distribution].filter(([n]) => n >= 400 && n <= 500).map(([, c]) => c));
  assert.equal(total, 2n ** 288n);
  console.log("400–500 code points under uniform choices (%)", Number(within * 100000000n / total) / 1000000);
});

test("only ordered outgoing text and the correct key recover the sample", async () => {
  const master = newMaster();
  for (const sample of samples) {
    const messages = await encode(sample, master, model);
    assert.equal(await decode([...messages], master, model), sample);
    assert.notDeepEqual(await encode(sample, master, model), messages);
    await assert.rejects(decode(messages, newMaster(), model), { name: "OperationError" });
    await assert.rejects(decode(messages.slice(1), master, model));
    await assert.rejects(decode(messages.toReversed(), master, model));
    const [first] = parse(messages[0], model[0]);
    const words = model[0].choices[0];
    messages[0] = words[(first + 1) % 4] + messages[0].slice(words[first].length);
    await assert.rejects(decode(messages, master, model), { name: "OperationError" });
  }
});

test("chat-v2 transmits every UTF-8 byte, including the last six characters", async () => {
  assert.deepEqual(lengthSamples.map(s => s.label), [6, 9, 19, 39, 50, 100]);
  assert.deepEqual(lengthSamples.map(s => [...s.text.normalize("NFC")].length), [6, 9, 19, 37, 48, 106]);
  await assert.rejects(encodeExample("未登録", newMaster(), model));
  for (const {text} of lengthSamples) {
    const key = newMaster();
    const messages = await encodeExample(text, key, model);
    const bytes = new TextEncoder().encode(text).length + 30 * Math.ceil([...text].length / 100);
    assert.equal(messages.length, Math.ceil(bytes / 2));
    assert.equal(await decodeExample(messages, key, model), text);
    await assert.rejects(decodeExample(messages, newMaster(), model));
    await assert.rejects(decodeExample(messages.slice(0, -1), key, model));
    await assert.rejects(decodeExample([...messages, messages[0]], key, model));
    if (text.length > 100) {
      const alternate = await encodeExample(text, key, model);
      const splice = messages.slice(0, 165).concat(alternate.slice(165));
      await assert.rejects(decodeExample(splice, key, model), { name: "OperationError" });
    }
    const [first] = parse(messages[0], model[0]);
    const options = model[0].choices[0];
    messages[0] = options[(first + 1) % 4] + messages[0].slice(options[first].length);
    await assert.rejects(decodeExample(messages, key, model), { name: "OperationError" });
  }
});


test("chat-v2 rejects missing, duplicated, edited and reordered replies", async () => {
  const key = newMaster();
  const text = "明日🌸\n集合";
  const { messages } = await send(text, key, model, "chat-v2");
  const read = rows => receive(rows, key, model, "chat-v2");
  const n = messages.length;
  for (const i of [0, Math.floor(n / 2), n - 1]) {
    const line = messages[i];
    const row = model[i % model.length];
    const [first] = parse(line, row);
    const words = row.choices[0];
    const changed = words[(first + 1) % words.length] + line.slice(words[first].length);
    assert.notDeepEqual(parse(changed, row), parse(line, row));
    for (const parts of [[], [line, line], [changed], [line.slice(1)], [" " + line],
      [line + "\u200b"], ["12:34 " + line], [line.slice(0, 1), line.slice(1)]]) {
      await assert.rejects(read(messages.toSpliced(i, 1, ...parts)));
    }
    const j = Math.min(i, n - 2);
    const [a, b] = messages.slice(j, j + 2);
    await assert.rejects(read(messages.toSpliced(j, 2, b, a)));
    await assert.rejects(read(messages.toSpliced(j, 2, a + b)));
    await assert.rejects(read(messages.toSpliced(j, 2)));
  }
  await assert.rejects(receive(messages, newMaster(), model, "chat-v2"));
  assert.equal((await read(messages)).text, text);
});
