const UI = {
  sw: {
    brand: "Mathematics Assistant",
    tagline: "Mwalimu wa hesabu mfukoni — maelezo wazi, lugha unayoelewa.",
    label: "Swali la hesabu",
    placeholder: "Andika swali. Mfano:\n2x - 1 = 5",
    composeHint: "Ctrl + Enter kutuma",
    solve: "Tatua",
    resultKicker: "Suluhisho",
    langAria: "Lugha",
    examplesAria: "Mifano",
    solving: "Inatatua…",
    wait: "Subiri kidogo…",
    ready: "Tayari",
    error: "Hitilafu",
    failed: "Imeshindwa kuunganisha na seva. Hakikisha app.py inaendesha (port 5001).",
    problem: "Tatizo limetokea.",
    examples: [
      { label: "Sets", q: "{1,2,3} union {2,4}" },
      { label: "Logic", q: "truth table: p AND q" },
      { label: "Distance", q: "distance (0,0) and (3,4)" },
      { label: "f(x)", q: "f(x)=x^2+1; f(3)" },
      { label: "Trig", q: "sin(pi/6)" },
      { label: "LP", q: "maximize 3x+4y\nx+y<=10\n2x+y<=12\nx>=0\ny>=0" },
      { label: "d/dx", q: "d/dx(x^3+2x)" },
      { label: "∫", q: "integrate(x^2, (x,0,1))" },
      { label: "Word", q: "The sum of two numbers is 20 and the difference is 4" },
    ],
  },
  en: {
    brand: "Mathematics Assistant",
    tagline: "A pocket math tutor — clear steps in the language you speak.",
    label: "Math problem",
    placeholder: "Write a problem. Example:\n2x - 1 = 5",
    composeHint: "Ctrl + Enter to submit",
    solve: "Solve",
    resultKicker: "Solution",
    langAria: "Language",
    examplesAria: "Examples",
    solving: "Solving…",
    wait: "Please wait…",
    ready: "Ready",
    error: "Error",
    failed: "Could not reach the server. Make sure app.py is running (port 5001).",
    problem: "Something went wrong.",
    examples: [
      { label: "Sets", q: "{1,2,3} union {2,4}" },
      { label: "Logic", q: "truth table: p AND q" },
      { label: "Distance", q: "distance (0,0) and (3,4)" },
      { label: "f(x)", q: "f(x)=x^2+1; f(3)" },
      { label: "Trig", q: "sin(pi/6)" },
      { label: "LP", q: "maximize 3x+4y\nx+y<=10\n2x+y<=12\nx>=0\ny>=0" },
      { label: "d/dx", q: "d/dx(x^3+2x)" },
      { label: "∫", q: "integrate(x^2, (x,0,1))" },
      { label: "Word", q: "The sum of two numbers is 20 and the difference is 4" },
    ],
  },
  ar: {
    brand: "مساعد الرياضيات",
    tagline: "معلّم رياضيات في جيبك — شرح واضح بلغتك.",
    label: "المسألة الرياضية",
    placeholder: "اكتب المسألة. مثال:\n2x - 1 = 5",
    composeHint: "Ctrl + Enter للإرسال",
    solve: "حلّ",
    resultKicker: "الحل",
    langAria: "اللغة",
    examplesAria: "أمثلة",
    solving: "جاري الحل…",
    wait: "يرجى الانتظار…",
    ready: "جاهز",
    error: "خطأ",
    failed: "تعذّر الاتصال بالخادم. تأكد أن app.py يعمل (المنفذ 5001).",
    problem: "حدثت مشكلة.",
    examples: [
      { label: "مجموعات", q: "{1,2,3} union {2,4}" },
      { label: "منطق", q: "truth table: p AND q" },
      { label: "مسافة", q: "distance (0,0) and (3,4)" },
      { label: "f(x)", q: "f(x)=x^2+1; f(3)" },
      { label: "مثلثات", q: "sin(pi/6)" },
      { label: "LP", q: "maximize 3x+4y\nx+y<=10\n2x+y<=12\nx>=0\ny>=0" },
      { label: "d/dx", q: "d/dx(x^3+2x)" },
      { label: "∫", q: "integrate(x^2, (x,0,1))" },
      { label: "كلامية", q: "The sum of two numbers is 20 and the difference is 4" },
    ],
  },
};

const form = document.getElementById("solve-form");
const input = document.getElementById("question");
const result = document.getElementById("result");
const answer = document.getElementById("answer");
const statusEl = document.getElementById("result-status");
const solveBtn = document.getElementById("solve-btn");
const examplesEl = document.getElementById("examples");

let lang = localStorage.getItem("math-assistant-lang") || "sw";

function renderExamples() {
  const strings = UI[lang];
  examplesEl.innerHTML = "";
  examplesEl.setAttribute("aria-label", strings.examplesAria);
  strings.examples.forEach((item) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "example";
    button.textContent = item.label;
    button.addEventListener("click", () => {
      input.value = item.q;
      input.focus();
      form.requestSubmit();
    });
    examplesEl.appendChild(button);
  });
}

function applyLanguage(nextLang) {
  if (nextLang === "en") lang = "en";
  else if (nextLang === "ar") lang = "ar";
  else lang = "sw";

  localStorage.setItem("math-assistant-lang", lang);
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.body.classList.toggle("rtl", lang === "ar");

  const strings = UI[lang];
  document.title = strings.brand;

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (strings[key]) el.textContent = strings[key];
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.dataset.i18nPlaceholder;
    if (strings[key]) el.placeholder = strings[key];
  });
  document.querySelectorAll("[data-i18n-aria]").forEach((el) => {
    const key = el.dataset.i18nAria;
    if (strings[key]) el.setAttribute("aria-label", strings[key]);
  });
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    const active = btn.dataset.lang === lang;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  });

  renderExamples();
  if (!result.hidden && input.value.trim()) form.requestSubmit();
}

function addStep({ title, math = "", kind = "plain", index = null }) {
  const step = document.createElement("article");
  step.className = `step ${kind}`;

  if (kind !== "plain") {
    const badge = document.createElement("div");
    badge.className = "step-index";
    badge.textContent = index ?? "•";
    step.appendChild(badge);
  }

  const body = document.createElement("div");
  body.className = "step-body";
  const titleEl = document.createElement("p");
  titleEl.className = "step-title";
  titleEl.textContent = title;
  body.appendChild(titleEl);

  if (math) {
    const mathEl = document.createElement("p");
    mathEl.className = "step-math";
    mathEl.textContent = math;
    body.appendChild(mathEl);
  }

  step.appendChild(body);
  answer.appendChild(step);
}

function renderSteps(steps) {
  answer.innerHTML = "";
  if (!steps || !steps.length) {
    answer.innerHTML = `<p class="loading-line">${UI[lang].problem}</p>`;
    return;
  }
  steps.forEach((step) => {
    addStep({
      title: step.title || "",
      math: step.math || "",
      kind: step.kind || "plain",
      index: step.index,
    });
  });
}

function renderAnswer(text) {
  const lines = text
    .split("\n")
    .map((line) => line.trimEnd())
    .filter((line) => line.trim().length > 0);

  const steps = [];
  let stepNo = 0;
  let i = 0;
  while (i < lines.length) {
    const line = lines[i].trim();
    const isFinal = /^(jibu|answer|الجواب)[:：]/i.test(line);
    const isStep = /^(hatua|step|خطوة)\s*\d+/i.test(line);
    const isCheck = /^(ukaguzi|check|التحقق)[:：]/i.test(line);
    const mathLines = [];
    while (i + 1 < lines.length && /^\s{2,}/.test(lines[i + 1])) {
      i += 1;
      mathLines.push(lines[i].trim());
    }
    const math = mathLines.join("\n");
    if (isStep) {
      stepNo += 1;
      steps.push({ kind: "numbered", index: String(stepNo), title: line, math });
    } else if (isFinal) {
      steps.push({ kind: "final", index: "✓", title: line, math });
    } else if (isCheck) {
      steps.push({ kind: "check", index: "✓", title: line, math });
    } else {
      steps.push({ kind: "plain", index: null, title: line, math });
    }
    i += 1;
  }
  renderSteps(steps);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) return;

  const strings = UI[lang];
  result.hidden = false;
  statusEl.textContent = strings.solving;
  answer.innerHTML = `<p class="loading-line">${strings.wait}</p>`;
  solveBtn.classList.add("loading");
  result.scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const response = await fetch("/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, lang }),
    });
    const data = await response.json();
    statusEl.textContent = data.ok ? strings.ready : strings.error;
    if (Array.isArray(data.steps) && data.steps.length) {
      renderSteps(data.steps);
    } else {
      renderAnswer(data.answer || strings.problem);
    }
    result.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch {
    statusEl.textContent = strings.error;
    answer.innerHTML = `<p class="loading-line">${strings.failed}</p>`;
  } finally {
    solveBtn.classList.remove("loading");
  }
});

input.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll(".lang-btn").forEach((btn) => {
  btn.addEventListener("click", () => applyLanguage(btn.dataset.lang));
});

applyLanguage(lang);
