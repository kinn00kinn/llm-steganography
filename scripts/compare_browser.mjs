// Run the published chat-v2 codec with Node Web Crypto on the same NFC strings.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { lengthSamples } from "../pages/chat.js";
import { isRejection, loadModel, newMaster, receive, send } from "../pages/chat-codec.js";

const bytes = readFileSync(new URL("../pages/data/chat-v1.json", import.meta.url));
const examples = new Map(lengthSamples.slice(0, 5).map(({ text }) => [String([...text].length), text]));
const long = [...lengthSamples.at(-1).text];
examples.set("100", long.slice(0, 100).join(""));
examples.set("tail", long.slice(100).join(""));
for (const sample of ["48", "37", "19", "6", "9", "48", "37", "100", "tail"]) {
  const text = examples.get(sample);
  const key = newMaster();
  const start = performance.now();
  const { messages, hash } = await send(text, key, await loadModel(bytes), "chat-v2");
  const receiver = await loadModel(bytes);
  const restored = await receive(messages.join("\r\n").split("\r\n"), key, receiver, "chat-v2");
  assert.equal(restored.text, text);
  assert.equal(restored.hash, hash);
  const edit = (messages[0].startsWith("あ") ? "い" : "あ") + [...messages[0]].slice(1).join("");
  const cases = [
    [newMaster(), messages], [key, messages.slice(0, -1)],
    [key, [messages[1], messages[0], ...messages.slice(2)]],
    [key, [edit, ...messages.slice(1)]],
  ];
  for (const [testKey, trial] of cases) {
    await assert.rejects(receive(trial, testKey, receiver, "chat-v2"), isRejection);
  }
  console.log(JSON.stringify({ sample, profile: "chat-v2", bits: (30 + Buffer.byteLength(text))*8,
    characters: [...messages.join("")].length, outgoing: messages.length, exact: true,
    rejection_checks: cases.length, status: "verified",
    seconds: Number(((performance.now()-start)/1000).toFixed(4)), messages }));
}
