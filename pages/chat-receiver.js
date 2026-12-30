// A fresh worker for each receipt. No sample list, expected digest, or DOM.
import { fetchModel, isRejection, receive } from "./chat-codec.js?v=0e4d9cad016e";

self.onmessage = async ({ data: { messages, master, version } }) => {
  try {
    const model = await fetchModel();
    const receipt = await receive(messages, master, model, version);
    self.postMessage({ status: "verified", ...receipt });
  } catch (error) {
    self.postMessage({ status: isRejection(error) ? "rejected" : "unavailable" });
  }
};
