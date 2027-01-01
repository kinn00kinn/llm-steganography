// Only trial 1 has reviewed, publishable text. Keep it independent of the metrics picker.
export function showPair(container, study) {
  const trial = study.trials[0];
  const {fixed, v6} = trial;
  if (trial.sample !== "48" || trial.trial !== 1 || fixed.bits !== v6.bits ||
      [fixed, v6].some(r => r.status !== "verified" || r.messages.length !== r.outgoing)) {
    throw Error("Missing reviewed transcripts");
  }

  function element(tag, text) {
    const el = document.createElement(tag);
    el.textContent = text;
    return el;
  }

  function column(record, label, topic) {
    const section = document.createElement("section");
    const heading = element("h3", label);
    const count = element("strong", record.characters.toLocaleString("ja-JP") + "字");
    const seconds = record.seconds.toFixed(record.seconds < 1 ? 3 : 1);
    const info = element("p", topic + " · " + record.outgoing + "通 · " + seconds + "秒");
    const messages = document.createElement("ol");
    messages.setAttribute("aria-label", label + "の送信文");
    for (const line of record.messages) messages.append(element("li", line));
    section.append(heading, count, info, messages);
    return section;
  }

  const diff = fixed.characters - v6.characters;
  const summary = element("p", "両方とも復元に成功。Qwen3 の送信文は");
  summary.append(element("strong", diff + "字（" + (100 * diff / fixed.characters).toFixed(1) + "%）短く"),
    "なりました。");
  const source = element("details", "");
  source.append(element("summary", "埋め込んだ48文字のメモを見る"), element("p", trial.text));
  const columns = document.createElement("div");
  columns.className = "columns";
  columns.id = "transcripts";
  columns.append(column(fixed, "LLM なし", "固定の4択・パン屋巡り"),
    column(v6, "LLM あり", "Qwen3 v6・鎌倉旅行"));

  const toggle = element("button", "両方の全文を読む ↓");
  toggle.type = "button";
  toggle.setAttribute("aria-controls", columns.id);
  toggle.setAttribute("aria-expanded", "false");
  toggle.onclick = () => {
    const open = columns.classList.toggle("expanded");
    toggle.setAttribute("aria-expanded", String(open));
    toggle.textContent = open ? "冒頭だけに戻す ↑" : "両方の全文を読む ↓";
    if (!open) container.scrollIntoView();
  };
  container.replaceChildren(summary, source, columns, toggle);
}
