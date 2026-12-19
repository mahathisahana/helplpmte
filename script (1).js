/* Askora HelpMate – chat front end.
 *
 * 1. Tries the Python (Flask + NLTK) API at  api/chat.
 * 2. If there is no backend (e.g. GitHub Pages), it falls back to a
 *    browser-side matcher that uses the same idea: TF-IDF + cosine similarity.
 */

const chat = document.getElementById("chat");
const form = document.getElementById("form");
const input = document.getElementById("input");
const chipsBox = document.getElementById("chips");
const statusText = document.getElementById("statusText");

const MATCH_THRESHOLD = 0.30;
const HINT_THRESHOLD = 0.12;
const AVATAR = `<div class="avatar avatar-sm" aria-hidden="true"><svg viewBox="0 0 64 64"><circle cx="32" cy="34" r="24" fill="#FFF9EE"/><path d="M32 10 C32 4 40 2 44 6 C40 10 36 11 32 10Z" fill="#9DB88F"/><circle cx="23" cy="32" r="3.2" fill="#4A3F5C"/><circle cx="41" cy="32" r="3.2" fill="#4A3F5C"/><path d="M25 41 Q32 48 39 41" fill="none" stroke="#4A3F5C" stroke-width="2.6" stroke-linecap="round"/></svg></div>`;

let faqs = [];
let local = null;          // browser-side index (built on demand)
let backendAlive = true;   // flips to false after the first failed API call

/* ---------- UI helpers ---------- */
function addMessage(text, who, opts = {}) {
  const row = document.createElement("div");
  row.className = `row ${who}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble" + (opts.unsure ? " unsure" : "");
  bubble.textContent = text;
  if (opts.meta) {
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = opts.meta;
    bubble.appendChild(meta);
  }
  if (who === "bot") row.insertAdjacentHTML("beforeend", AVATAR);
  row.appendChild(bubble);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
  return row;
}

function showTyping() {
  const row = addMessage("", "bot");
  row.querySelector(".bubble").innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
  return row;
}

function setChips(questions) {
  chipsBox.innerHTML = "";
  questions.forEach((q) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = q;
    b.addEventListener("click", () => send(q));
    chipsBox.appendChild(b);
  });
}

/* ---------- browser-side matcher (fallback) ---------- */
const STOP = new Set(("a an the is are am was were be been to of and or in on at for with i me my you your it its this that these those can do does did how what when where which who will would should could please there any so if about as by from have has had just into than then them they we our us").split(" "));

function stem(w) {
  if (w.length > 4 && w.endsWith("ies")) return w.slice(0, -3) + "y";
  if (w.length > 4 && w.endsWith("sses")) return w.slice(0, -2);
  for (const suf of ["ing", "ed", "ly", "es", "s"]) {
    if (w.length > suf.length + 2 && w.endsWith(suf) && !w.endsWith("ss")) return w.slice(0, -suf.length);
  }
  return w;
}

function preprocess(text) {
  const tokens = (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter((t) => !STOP.has(t)).map(stem);
  const grams = tokens.slice();
  for (let i = 0; i < tokens.length - 1; i++) grams.push(tokens[i] + " " + tokens[i + 1]);
  return grams;
}

function buildLocalIndex() {
  const rows = [];
  faqs.forEach((f, i) => {
    [f.question, ...(f.variants || [])].forEach((p) => {
      const terms = preprocess(p);
      if (terms.length) rows.push({ faq: i, terms });
    });
  });
  const df = new Map();
  rows.forEach((r) => new Set(r.terms).forEach((t) => df.set(t, (df.get(t) || 0) + 1)));
  const n = rows.length;
  const idf = (t) => Math.log((1 + n) / (1 + (df.get(t) || 0))) + 1;
  const vectorize = (terms) => {
    const tf = new Map();
    terms.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
    const vec = new Map();
    let norm = 0;
    tf.forEach((c, t) => {
      if (!df.has(t)) return;           // unknown words carry no signal
      const w = c * idf(t);
      vec.set(t, w);
      norm += w * w;
    });
    norm = Math.sqrt(norm) || 1;
    vec.forEach((w, t) => vec.set(t, w / norm));
    return vec;
  };
  rows.forEach((r) => (r.vec = vectorize(r.terms)));
  return { rows, vectorize };
}

function cosine(a, b) {
  let dot = 0;
  const [small, big] = a.size < b.size ? [a, b] : [b, a];
  small.forEach((w, t) => { if (big.has(t)) dot += w * big.get(t); });
  return dot;
}

function localAnswer(message) {
  if (!local) local = buildLocalIndex();
  const terms = preprocess(message);
  const scores = new Array(faqs.length).fill(0);
  if (terms.length) {
    const q = local.vectorize(terms);
    local.rows.forEach((r) => { scores[r.faq] = Math.max(scores[r.faq], cosine(q, r.vec)); });
  }
  const ranked = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
  const [bestScore, best] = ranked[0];
  if (bestScore >= MATCH_THRESHOLD) {
    return { matched: true, answer: faqs[best].answer, matched_question: faqs[best].question, confidence: +bestScore.toFixed(2), suggestions: [] };
  }
  let suggestions = ranked.slice(0, 3).filter(([s]) => s >= HINT_THRESHOLD).map(([, i]) => faqs[i].question);
  if (!suggestions.length) suggestions = faqs.slice(2).sort(() => Math.random() - 0.5).slice(0, 3).map((f) => f.question);
  return { matched: false, answer: "I'm not sure I understood that one. Try rephrasing it, or pick a question below. You can also email support@askora.example.", matched_question: null, confidence: 0, suggestions };
}

/* ---------- ask the bot ---------- */
async function getAnswer(message) {
  if (backendAlive) {
    try {
      const res = await fetch("api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });
      if (!res.ok) throw new Error("no backend");
      return await res.json();
    } catch (e) {
      backendAlive = false;
      statusText.textContent = "Ready to help (browser mode)";
    }
  }
  return localAnswer(message);
}

async function send(text) {
  text = text.trim();
  if (!text) return;
  addMessage(text, "user");
  input.value = "";
  setChips([]);
  const typing = showTyping();
  const [data] = await Promise.all([getAnswer(text), new Promise((r) => setTimeout(r, 500))]);
  typing.remove();
  addMessage(data.answer, "bot", {
    unsure: !data.matched,
    meta: data.matched && data.matched_question && data.confidence < 0.99 ? `Matched: “${data.matched_question}”` : "",
  });
  if (!data.matched) setChips(data.suggestions);
  input.focus();
}

form.addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });

/* ---------- start ---------- */
(async function init() {
  try {
    faqs = await (await fetch("faqs.json")).json();
  } catch (e) {
    addMessage("I couldn't load my FAQ list. If you opened this file directly, run it through a local server (see the README).", "bot", { unsure: true });
    return;
  }
  addMessage("Hi, I'm Askora HelpMate. Ask me about courses, payments, certificates or your account.", "bot");
  setChips(["How do I enroll in a course?", "What is your refund policy?", "Will I get a certificate?", "How do I contact support?"]);
})();
