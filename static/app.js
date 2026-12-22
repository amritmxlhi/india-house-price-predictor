(() => {
  const form = document.getElementById("form");
  const result = document.getElementById("result");
  const button = document.getElementById("submit");
  let hasResult = false, timer = null, inflight = null;

  // Indian formatting: 8550000 -> "₹85.5 Lakh", 12500000 -> "₹1.25 Cr"
  function inr(value) {
    const v = Math.abs(value);
    if (v >= 99.95e5) return "₹" + (value / 1e7).toFixed(2) + " Cr";
    if (v >= 1e5) return "₹" + (value / 1e5).toFixed(1) + " Lakh";
    return "₹" + Math.round(value).toLocaleString("en-IN");
  }
  const full = (value) => "₹" + Math.round(value).toLocaleString("en-IN");

  function readForm() {
    const payload = {};
    for (const [key, value] of new FormData(form).entries()) payload[key] = value;
    for (const name of ["has_lift", "gated_society", "near_metro"]) payload[name] = form.elements[name].checked;
    return payload;
  }

  function clearErrors() {
    form.querySelectorAll(".error").forEach((el) => (el.textContent = ""));
    form.querySelectorAll("[aria-invalid]").forEach((el) => el.removeAttribute("aria-invalid"));
  }

  function showErrors(fields) {
    let first = null;
    for (const [name, message] of Object.entries(fields)) {
      const slot = document.getElementById("err-" + name);
      const input = form.elements[name];
      if (slot) slot.textContent = message;
      if (input && input.setAttribute) { input.setAttribute("aria-invalid", "true"); first = first || input; }
    }
    if (first && first.focus) first.focus();
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function block(title, content) {
    const section = el("div", "block");
    section.append(el("h2", "", title), content);
    return section;
  }

  function render(data) {
    result.replaceChildren();
    result.append(el("p", "caption", "Estimated price"), el("p", "price", inr(data.price)));
    result.append(el("p", "sub", `${full(data.price)}  ·  about ${full(data.price_per_sqft)} per sq ft`));

    const range = el("div", "range");
    const marker = el("div", "marker");
    const span = data.high - data.low || 1;
    marker.style.left = Math.min(100, Math.max(0, ((data.price - data.low) / span) * 100)) + "%";
    range.append(el("div", "tick low"), el("div", "tick high"), marker);
    const labels = el("div", "range-labels");
    labels.append(el("span", "", inr(data.low)), el("span", "", inr(data.high)));
    result.append(range, labels);
    result.append(el("p", "note",
      `About ${Math.round(data.interval_level * 100)}% of similar properties sell within this range. The model’s typical error is ${data.model.median_error_pct}%.`));

    if (data.warnings.length) {
      const list = el("ul", "warnings");
      data.warnings.forEach((w) => list.append(el("li", "", w)));
      result.append(list);
    }

    if (data.what_if.length) {
      const list = el("ul", "rows");
      data.what_if.forEach((item) => {
        const row = el("li");
        const up = item.delta > 0;
        row.append(el("span", "", item.label),
          el("span", up ? "up" : "down", `${up ? "+" : "−"}${inr(Math.abs(item.delta))} (${up ? "+" : "−"}${Math.abs(item.percent)}%)`));
        list.append(row);
      });
      result.append(block("What would change the price", list));
    }

    const top = data.city_comparison[0].price || 1;
    const bars = el("ul", "bars");
    data.city_comparison.forEach((item) => {
      const row = el("li", item.selected ? "sel" : "");
      const track = el("div", "track"), fill = el("div", "fill");
      fill.style.width = Math.max(3, (item.price / top) * 100) + "%";
      track.append(fill);
      row.append(el("span", "", item.city), track, el("span", "val", inr(item.price)));
      bars.append(row);
    });
    result.append(block("The same property in other cities", bars));
  }

  function renderProblem(message) {
    result.replaceChildren(el("p", "empty", message));
  }

  async function estimate() {
    if (inflight) inflight.abort();
    inflight = new AbortController();
    clearErrors();
    button.disabled = true;
    try {
      const response = await fetch("/api/predict", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readForm()), signal: inflight.signal,
      });
      const data = await response.json();
      if (response.ok) { render(data); hasResult = true; }
      else if (response.status === 422) { showErrors(data.fields); renderProblem("Fix the highlighted fields to get an estimate."); }
      else renderProblem(data.message || "The estimate failed. Please try again.");
    } catch (err) {
      if (err.name !== "AbortError") renderProblem("Couldn’t reach the server. Check your connection and try again.");
    } finally {
      button.disabled = false;
    }
  }

  form.addEventListener("submit", (event) => { event.preventDefault(); estimate(); });
  form.addEventListener("input", () => {
    if (!hasResult) return;
    clearTimeout(timer);
    timer = setTimeout(estimate, 350);
  });
})();
