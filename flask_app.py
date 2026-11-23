import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 0.4  # same cutoff as the FastAPI version

app = Flask(__name__)

model = pickle.load(open(os.path.join(BASE_DIR, "churn_model.pkl"), "rb"))
preprocessor = pickle.load(open(os.path.join(BASE_DIR, "preprocessor.pkl"), "rb"))

CHOICES = {
    "gender": ["Male", "Female"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Partner",
    "Dependents": "Dependents", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}
DEFAULTS = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 70.0, "TotalCharges": 840.0,
}
REQUIRED = list(CHOICES) + ["tenure", "MonthlyCharges"]  # TotalCharges may be blank

# Single-change "what if" scenarios: (field, new value, description, needs internet)
SCENARIOS = [
    ("Contract", "One year", "Move to a 1-year contract", False),
    ("Contract", "Two year", "Move to a 2-year contract", False),
    ("TechSupport", "Yes", "Add tech support", True),
    ("OnlineSecurity", "Yes", "Add online security", True),
    ("OnlineBackup", "Yes", "Add online backup", True),
    ("DeviceProtection", "Yes", "Add device protection", True),
    ("PaymentMethod", "Credit card (automatic)", "Pay by credit card (automatic)", False),
    ("PaymentMethod", "Bank transfer (automatic)", "Pay by bank transfer (automatic)", False),
    ("PaperlessBilling", "No", "Switch to paper billing", False),
]


def feature_engineering(df):
    df = df.copy()

    df["num_services"] = (
        df[["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]] == "Yes"
    ).sum(axis=1)

    df["is_monthly_contract"] = (df["Contract"] == "Month-to-month").astype(int)

    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(1)
    df["tenure"] = df["tenure"].replace(0, 1)

    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # A single row has no median to fall back on, so estimate from monthly charges
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    df["avg_monthly_charges"] = df["TotalCharges"] / df["tenure"]

    df["tenure_group"] = pd.cut(
        df["tenure"].clip(upper=72),
        bins=[0, 12, 24, 48, 60, 72],
        labels=["0-1 yr", "1-2 yr", "2-4 yr", "4-5 yr", "5-6 yr"],
    )
    return df


def validate(data):
    missing = [f for f in REQUIRED if f not in data or data[f] in (None, "")]
    if missing:
        raise ValueError("Missing fields: " + ", ".join(missing))
    return {**data, "TotalCharges": data.get("TotalCharges", "")}


def predict_batch(records):
    df = pd.DataFrame(records)
    df = feature_engineering(df)
    df = df.reindex(columns=preprocessor.feature_names_in_, fill_value=0)
    processed = preprocessor.transform(df)
    return [float(p) for p in model.predict_proba(processed)[:, 1]]


def predict_churn(data):
    prob = predict_batch([validate(data)])[0]
    return {"churn_probability": prob, "churn": int(prob > THRESHOLD)}


def what_if(data):
    """Try each single change and report how the churn probability moves."""
    data = validate(data)
    scenarios = []
    for field, value, text, needs_internet in SCENARIOS:
        if data.get(field) == value:
            continue
        if needs_internet and data.get("InternetService") == "No":
            continue
        scenarios.append((field, value, text))
    if not scenarios:
        return []
    records = [data] + [{**data, f: v} for f, v, _ in scenarios]
    probs = predict_batch(records)
    base = probs[0]
    out = [
        {"field": f, "value": v, "text": t, "probability": p, "delta": p - base}
        for (f, v, t), p in zip(scenarios, probs[1:])
    ]
    out.sort(key=lambda s: s["delta"])
    return out


PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Churn Prediction</title>
<style>
  :root { --bg:#f4f5f9; --card:#ffffff; --text:#1d2230; --muted:#6a7183; --border:#dcdfe8;
          --accent:#3b5bdb; --good:#2f9e44; --warn:#f08c00; --bad:#e03131; --track:#e6e8f0; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#13151b; --card:#1c1f28; --text:#e8eaf1; --muted:#9aa1b3; --border:#30343f;
            --accent:#7b93ff; --good:#51cf66; --warn:#ffa94d; --bad:#ff6b6b; --track:#2a2e3a; }
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:1140px; margin:0 auto; padding:28px 16px 64px; }
  header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:12px; margin-bottom:20px; }
  h1 { margin:0; font-size:1.6rem; }
  .sub { color:var(--muted); margin:4px 0 0; }
  .layout { display:grid; grid-template-columns:1fr 380px; gap:20px; align-items:start; }
  @media (max-width:920px) { .layout { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px; margin-bottom:16px; }
  .card h2 { margin:0 0 14px; font-size:1rem; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; }
  label { display:block; font-size:.8rem; color:var(--muted); margin-bottom:4px; }
  select, input[type=number] { width:100%; padding:9px 10px; border:1px solid var(--border); border-radius:8px;
          background:var(--bg); color:var(--text); font-size:.92rem; }
  select:disabled, input:read-only { opacity:.55; }
  .pair { display:flex; gap:10px; align-items:center; }
  .pair input[type=range] { flex:1; accent-color:var(--accent); }
  .pair input[type=number] { width:88px; }
  .toolbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  button { font:inherit; cursor:pointer; border-radius:8px; border:1px solid var(--border); background:var(--card);
           color:var(--text); padding:8px 14px; }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  .switch { display:inline-flex; align-items:center; gap:6px; font-size:.85rem; color:var(--muted); cursor:pointer; margin:0; }
  .sticky { position:sticky; top:16px; }
  .gauge { width:100%; max-width:300px; display:block; margin:0 auto; }
  .gauge .track { fill:none; stroke:var(--track); stroke-width:16; stroke-linecap:round; }
  .gauge .fill { fill:none; stroke:var(--muted); stroke-width:16; stroke-linecap:round;
                 transition:stroke-dashoffset .6s ease, stroke .3s; }
  .gauge .tick { stroke:var(--text); stroke-width:2; opacity:.6; }
  .pct { text-align:center; font-size:2.4rem; font-weight:700; margin-top:-34px; }
  .verdict { text-align:center; font-weight:600; margin-top:2px; padding:6px 12px; border-radius:999px; display:table; margin-left:auto; margin-right:auto; }
  .verdict.high { background:color-mix(in srgb, var(--bad) 18%, transparent); color:var(--bad); }
  .verdict.mid  { background:color-mix(in srgb, var(--warn) 18%, transparent); color:var(--warn); }
  .verdict.low  { background:color-mix(in srgb, var(--good) 18%, transparent); color:var(--good); }
  .hint { text-align:center; color:var(--muted); font-size:.8rem; margin-top:8px; }
  .err { color:var(--bad); font-size:.9rem; margin-top:10px; text-align:center; }
  .sug { display:flex; align-items:center; gap:10px; padding:9px 0; border-top:1px solid var(--border); }
  .sug:first-of-type { border-top:0; }
  .sug .t { flex:1; font-size:.88rem; }
  .sug .d { font-size:.8rem; color:var(--muted); }
  .sug .delta { font-weight:600; color:var(--good); white-space:nowrap; font-size:.9rem; }
  .sug button { padding:4px 10px; font-size:.8rem; }
  .note { color:var(--muted); font-size:.75rem; margin-top:10px; }
  .hist { display:flex; align-items:center; gap:10px; padding:7px 8px; margin:0 -8px; border-radius:8px; cursor:pointer; font-size:.85rem; }
  .hist:hover { background:var(--bg); }
  .hist .bar { flex:1; height:8px; border-radius:4px; background:var(--track); overflow:hidden; }
  .hist .bar > i { display:block; height:100%; }
  .hist .p { width:46px; text-align:right; font-weight:600; }
  .hist .m { color:var(--muted); font-size:.78rem; flex:1.4; }
  .empty { color:var(--muted); font-size:.85rem; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>📉 Customer Churn Prediction</h1>
      <p class="sub">Change anything on the left and the prediction updates instantly.</p>
    </div>
    <div class="toolbar">
      <button type="button" id="preset-loyal">😊 Loyal customer</button>
      <button type="button" id="preset-risky">⚠️ At-risk customer</button>
      <button type="button" id="reset">Reset</button>
    </div>
  </header>

  <div class="layout">
    <div>
      <div class="card">
        <h2>👤 Customer</h2>
        <div class="grid">
          {{ sel("gender") }}{{ sel("SeniorCitizen") }}{{ sel("Partner") }}{{ sel("Dependents") }}
        </div>
        <div style="margin-top:14px">
          <label for="tenure">Tenure (months)</label>
          <div class="pair">
            <input type="range" id="tenure_r" min="0" max="72" step="1">
            <input type="number" id="tenure" min="0" max="72" step="1">
          </div>
        </div>
      </div>

      <div class="card">
        <h2>📡 Services</h2>
        <div class="grid">
          {{ sel("PhoneService") }}{{ sel("MultipleLines") }}{{ sel("InternetService") }}
          {{ sel("OnlineSecurity") }}{{ sel("OnlineBackup") }}{{ sel("DeviceProtection") }}
          {{ sel("TechSupport") }}{{ sel("StreamingTV") }}{{ sel("StreamingMovies") }}
        </div>
      </div>

      <div class="card">
        <h2>💳 Billing</h2>
        <div class="grid">
          {{ sel("Contract") }}{{ sel("PaperlessBilling") }}{{ sel("PaymentMethod") }}
        </div>
        <div style="margin-top:14px">
          <label for="MonthlyCharges">Monthly charges</label>
          <div class="pair">
            <input type="range" id="MonthlyCharges_r" min="18" max="120" step="0.5">
            <input type="number" id="MonthlyCharges" min="0" step="0.01">
          </div>
        </div>
        <div style="margin-top:14px">
          <label for="TotalCharges">Total charges</label>
          <div class="pair">
            <input type="number" id="TotalCharges" min="0" step="0.01" style="flex:1; width:auto">
            <label class="switch"><input type="checkbox" id="autoTotal" checked> Auto (monthly × tenure)</label>
          </div>
        </div>
      </div>
    </div>

    <div class="sticky">
      <div class="card">
        <h2>Prediction</h2>
        <svg class="gauge" viewBox="0 0 200 112" aria-label="Churn probability gauge">
          <path class="track" d="M10 100 A90 90 0 0 1 190 100"/>
          <path class="fill" id="arc" d="M10 100 A90 90 0 0 1 190 100" stroke-dasharray="282.74" stroke-dashoffset="282.74"/>
          <line class="tick" id="tick"/>
        </svg>
        <div class="pct" id="pct">--</div>
        <div class="verdict" id="verdict" style="visibility:hidden">-</div>
        <div class="hint" id="hint">Flagged as churn above {{ (threshold * 100)|int }}%</div>
        <div class="err" id="err"></div>
        <div class="toolbar" style="justify-content:center; margin-top:14px">
          <label class="switch"><input type="checkbox" id="live" checked> Live updates</label>
          <button type="button" class="primary" id="go">Predict</button>
        </div>
      </div>

      <div class="card">
        <h2>💡 What would lower the risk?</h2>
        <div id="whatif"><div class="empty">Suggestions appear after a prediction.</div></div>
        <div class="note">Each suggestion changes one thing and keeps the rest the same. These are model estimates, not guarantees, and they don't change the price.</div>
      </div>

      <div class="card">
        <h2>🕘 Recent predictions</h2>
        <div id="history"><div class="empty">Nothing yet. Click an entry later to restore it.</div></div>
      </div>
    </div>
  </div>
</div>

<script>
const CFG = {{ cfg|tojson }};
const $ = (id) => document.getElementById(id);
const SELECTS = Object.keys(CFG.choices);
const ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
const history = [];
let seq = 0, timer = null, shownPct = 0;

const PRESETS = {
  loyal: { gender: "Female", SeniorCitizen: 0, Partner: "Yes", Dependents: "Yes", tenure: 60,
    PhoneService: "Yes", MultipleLines: "Yes", InternetService: "DSL", OnlineSecurity: "Yes",
    OnlineBackup: "Yes", DeviceProtection: "Yes", TechSupport: "Yes", StreamingTV: "No",
    StreamingMovies: "No", Contract: "Two year", PaperlessBilling: "No",
    PaymentMethod: "Credit card (automatic)", MonthlyCharges: 68.5 },
  risky: { gender: "Male", SeniorCitizen: 1, Partner: "No", Dependents: "No", tenure: 2,
    PhoneService: "Yes", MultipleLines: "No", InternetService: "Fiber optic", OnlineSecurity: "No",
    OnlineBackup: "No", DeviceProtection: "No", TechSupport: "No", StreamingTV: "Yes",
    StreamingMovies: "Yes", Contract: "Month-to-month", PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check", MonthlyCharges: 95.0 },
};

function colorFor(p) { return p >= CFG.threshold ? "var(--bad)" : p >= CFG.threshold * 0.6 ? "var(--warn)" : "var(--good)"; }
function levelFor(p) { return p >= CFG.threshold ? "high" : p >= CFG.threshold * 0.6 ? "mid" : "low"; }

/* ---------- form logic ---------- */
function applyRules() {
  const noNet = $("InternetService").value === "No";
  ADDONS.forEach((n) => {
    const el = $(n);
    if (noNet) {
      if (!el.disabled) el.dataset.prev = el.value;
      el.value = "No internet service";
      el.disabled = true;
    } else {
      if (el.disabled) {
        el.disabled = false;
        const prev = el.dataset.prev;
        el.value = prev && prev !== "No internet service" ? prev : "No";
      } else if (el.value === "No internet service") {
        el.value = "No";
      }
    }
  });
  const noPhone = $("PhoneService").value === "No";
  const ml = $("MultipleLines");
  if (noPhone) {
    if (!ml.disabled) ml.dataset.prev = ml.value;
    ml.value = "No phone service";
    ml.disabled = true;
  } else if (ml.disabled) {
    ml.disabled = false;
    const prev = ml.dataset.prev;
    ml.value = prev && prev !== "No phone service" ? prev : "No";
  } else if (ml.value === "No phone service") {
    ml.value = "No";
  }
}

function syncTotal() {
  const t = $("TotalCharges");
  const auto = $("autoTotal").checked;
  t.readOnly = auto;
  if (auto) {
    const v = (parseFloat($("MonthlyCharges").value) || 0) * (parseFloat($("tenure").value) || 0);
    t.value = v.toFixed(2);
  }
}

function pair(rangeId, numId) {
  const r = $(rangeId), n = $(numId);
  r.addEventListener("input", () => { n.value = r.value; onChange(); });
  n.addEventListener("input", () => { r.value = n.value; onChange(); });
}

function collect() {
  const d = {};
  SELECTS.forEach((k) => { d[k] = k === "SeniorCitizen" ? Number($(k).value) : $(k).value; });
  d.tenure = Number($("tenure").value);
  d.MonthlyCharges = Number($("MonthlyCharges").value);
  d.TotalCharges = $("TotalCharges").value === "" ? "" : Number($("TotalCharges").value);
  return d;
}

function setForm(d) {
  SELECTS.forEach((k) => { if (k in d) $(k).value = d[k]; });
  ADDONS.concat(["MultipleLines"]).forEach((k) => { $(k).disabled = false; delete $(k).dataset.prev; });
  $("tenure").value = d.tenure; $("tenure_r").value = d.tenure;
  $("MonthlyCharges").value = d.MonthlyCharges; $("MonthlyCharges_r").value = d.MonthlyCharges;
  if ("TotalCharges" in d && d.TotalCharges !== "") {
    $("TotalCharges").value = d.TotalCharges;
    $("autoTotal").checked = Math.abs(d.TotalCharges - d.MonthlyCharges * d.tenure) < 0.01;
  } else {
    $("autoTotal").checked = true;
  }
  applyRules(); syncTotal();
}

function onChange() {
  applyRules(); syncTotal();
  if ($("live").checked) { clearTimeout(timer); timer = setTimeout(analyze, 250); }
}

/* ---------- result display ---------- */
function animateNumber(to) {
  const from = shownPct, start = performance.now(), dur = 450;
  function step(now) {
    const k = Math.min(1, (now - start) / dur);
    const v = from + (to - from) * (1 - Math.pow(1 - k, 3));
    $("pct").textContent = v.toFixed(1) + "%";
    if (k < 1) requestAnimationFrame(step); else shownPct = to;
  }
  requestAnimationFrame(step);
}

function showResult(r) {
  const p = r.churn_probability, L = 282.74;
  const arc = $("arc");
  arc.style.strokeDashoffset = String(L * (1 - p));
  arc.style.stroke = colorFor(p);
  animateNumber(p * 100);
  const v = $("verdict");
  v.style.visibility = "visible";
  v.className = "verdict " + levelFor(p);
  v.textContent = r.churn ? "⚠️ Likely to churn" : p >= CFG.threshold * 0.6 ? "🟡 Watch closely" : "✅ Likely to stay";
  $("err").textContent = "";
}

function showSuggestions(list) {
  const box = $("whatif");
  const good = list.filter((s) => s.delta <= -0.005).slice(0, 5);
  if (!good.length) {
    box.innerHTML = '<div class="empty">No single change lowers the risk noticeably.</div>';
    return;
  }
  box.innerHTML = "";
  good.forEach((s) => {
    const row = document.createElement("div");
    row.className = "sug";
    const t = document.createElement("div");
    t.className = "t";
    t.textContent = s.text;
    const d = document.createElement("div");
    d.className = "d";
    d.textContent = "to " + (s.probability * 100).toFixed(1) + "%";
    t.appendChild(d);
    const delta = document.createElement("div");
    delta.className = "delta";
    delta.textContent = (s.delta * 100).toFixed(1) + " pts";
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = "Apply";
    b.addEventListener("click", () => { $(s.field).value = s.value; onChange(); if (!$("live").checked) analyze(); });
    row.append(t, delta, b);
    box.appendChild(row);
  });
}

function addHistory(d, p) {
  const last = history[0];
  if (last && JSON.stringify(last.d) === JSON.stringify(d)) return;
  history.unshift({ d: d, p: p });
  if (history.length > 6) history.pop();
  const box = $("history");
  box.innerHTML = "";
  history.forEach((h) => {
    const row = document.createElement("div");
    row.className = "hist";
    const m = document.createElement("div");
    m.className = "m";
    m.textContent = h.d.Contract + ", " + h.d.tenure + " mo";
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("i");
    fill.style.width = (h.p * 100) + "%";
    fill.style.background = colorFor(h.p);
    bar.appendChild(fill);
    const pc = document.createElement("div");
    pc.className = "p";
    pc.textContent = (h.p * 100).toFixed(0) + "%";
    row.append(m, bar, pc);
    row.addEventListener("click", () => { setForm(h.d); analyze(); });
    box.appendChild(row);
  });
}

/* ---------- server call ---------- */
async function analyze() {
  const mine = ++seq;
  const data = collect();
  try {
    const res = await fetch("/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
    const out = await res.json();
    if (mine !== seq) return;  // a newer request is already in flight
    if (!res.ok) throw new Error(out.error || "Request failed");
    showResult(out);
    showSuggestions(out.suggestions);
    addHistory(data, out.churn_probability);
  } catch (e) {
    if (mine === seq) $("err").textContent = e.message;
  }
}

/* ---------- wiring ---------- */
SELECTS.forEach((k) => $(k).addEventListener("change", onChange));
pair("tenure_r", "tenure");
pair("MonthlyCharges_r", "MonthlyCharges");
$("TotalCharges").addEventListener("input", onChange);
$("autoTotal").addEventListener("change", onChange);
$("go").addEventListener("click", analyze);
$("live").addEventListener("change", () => { if ($("live").checked) analyze(); });
$("preset-loyal").addEventListener("click", () => { setForm(PRESETS.loyal); analyze(); });
$("preset-risky").addEventListener("click", () => { setForm(PRESETS.risky); analyze(); });
$("reset").addEventListener("click", () => { setForm(CFG.defaults); analyze(); });

// threshold tick on the gauge
(function () {
  const a = Math.PI * (1 - CFG.threshold), tick = $("tick");
  tick.setAttribute("x1", 100 + 80 * Math.cos(a)); tick.setAttribute("y1", 100 - 80 * Math.sin(a));
  tick.setAttribute("x2", 100 + 102 * Math.cos(a)); tick.setAttribute("y2", 100 - 102 * Math.sin(a));
})();

setForm(CFG.defaults);
analyze();
</script>
</body>
</html>
"""


def sel(name):
    """Render one dropdown (exposed to the template)."""
    from markupsafe import Markup, escape

    opts = "".join(
        '<option value="{v}"{s}>{v}</option>'.format(
            v=escape(o), s=" selected" if str(DEFAULTS[name]) == str(o) else ""
        )
        for o in CHOICES[name]
    )
    return Markup(
        '<div><label for="{n}">{l}</label><select id="{n}">{o}</select></div>'.format(
            n=name, l=escape(LABELS[name]), o=opts
        )
    )


@app.route("/")
def index():
    cfg = {"choices": CHOICES, "defaults": DEFAULTS, "threshold": THRESHOLD}
    return render_template_string(PAGE, sel=sel, cfg=cfg, threshold=THRESHOLD)


@app.route("/analyze", methods=["POST"])
def analyze():
    """Prediction plus 'what-if' suggestions, used by the web page."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object in the request body."}), 400
    try:
        result = predict_churn(data)
        result["suggestions"] = what_if(data)
        return jsonify(result)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    """Plain JSON API, same contract as the FastAPI version."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object in the request body."}), 400
    try:
        return jsonify(predict_churn(data))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)