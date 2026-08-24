"""
CodeCraft Software House
========================
Single-file Flask application:
  - Marketing website (Home / Services / Courses / Internships / Contact)
  - Floating AI sales & quotation chatbot (bottom-right widget)
  - Chatbot is fully LLM-driven (Groq) using function/tool calling
  - SQLite persistence for sessions, messages, requirements and proposals

Run:
    pip install -r requirements.txt
    cp .env.example .env      # then fill in your GROQ_API_KEY
    python app.py

Then open http://127.0.0.1:5000
"""

import os
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, request, jsonify, render_template_string, g
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
APP_NAME = "CodeCraft Software House"
SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")
DATABASE = os.getenv("DATABASE_PATH", "codecraft.db")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

app = Flask(__name__)
app.secret_key = SECRET_KEY

# --------------------------------------------------------------------------
# Business data: services, pricing engine, courses, internships
# --------------------------------------------------------------------------
SERVICE_TYPES = [
    "Website Development",
    "Mobile App Development",
    "AI / ML Solution",
    "E-commerce Store",
    "Custom Software",
    "UI / UX Design",
]

# Base price in PKR by service + complexity tier
PRICE_TABLE = {
    "Website Development":     {"basic": 50000,  "standard": 120000, "premium": 250000},
    "Mobile App Development": {"basic": 100000, "standard": 250000, "premium": 500000},
    "AI / ML Solution":       {"basic": 150000, "standard": 350000, "premium": 700000},
    "E-commerce Store":       {"basic": 80000,  "standard": 180000, "premium": 350000},
    "Custom Software":        {"basic": 120000, "standard": 300000, "premium": 600000},
    "UI / UX Design":         {"basic": 30000,  "standard": 70000,  "premium": 150000},
}

TIMELINE_TABLE = {
    "basic": "2 - 3 weeks",
    "standard": "4 - 6 weeks",
    "premium": "8 - 12 weeks",
}

COURSES = [
    {"title": "Web Development Bootcamp", "duration": "8 weeks", "fee": "PKR 15,000",
     "desc": "HTML, CSS, JavaScript, PHP and MySQL from scratch to deployment."},
    {"title": "Python & AI Foundations", "duration": "6 weeks", "fee": "PKR 18,000",
     "desc": "Python programming, data handling, and intro to machine learning."},
    {"title": "Mobile App Development (Flutter)", "duration": "8 weeks", "fee": "PKR 20,000",
     "desc": "Build cross-platform Android/iOS apps with Flutter & Firebase."},
    {"title": "UI/UX Design Essentials", "duration": "4 weeks", "fee": "PKR 10,000",
     "desc": "Figma, design systems, wireframing and usability principles."},
]

INTERNSHIPS = [
    {"title": "Web Development Intern", "duration": "3 months", "mode": "On-site / Remote",
     "desc": "Work on live client projects using Flask, PHP and JavaScript."},
    {"title": "AI/ML Intern", "duration": "3 months", "mode": "Remote",
     "desc": "Assist in building and testing NLP & recommendation models."},
    {"title": "UI/UX Design Intern", "duration": "2 months", "mode": "Remote",
     "desc": "Design mockups and prototypes for real client projects."},
]


def calculate_price(service_type: str, complexity: str):
    service_type = service_type.strip()
    complexity = complexity.strip().lower()
    if service_type not in PRICE_TABLE:
        # fuzzy fallback: try partial match
        for key in PRICE_TABLE:
            if key.lower() in service_type.lower() or service_type.lower() in key.lower():
                service_type = key
                break
    if complexity not in TIMELINE_TABLE:
        complexity = "standard"
    price = PRICE_TABLE.get(service_type, PRICE_TABLE["Custom Software"])[complexity]
    timeline = TIMELINE_TABLE[complexity]
    return service_type, complexity, price, timeline


# --------------------------------------------------------------------------
# Database helpers
# --------------------------------------------------------------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT,
                    client_name TEXT,
                    client_email TEXT
                 )""")
    c.execute("""CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    role TEXT,
                    content TEXT,
                    created_at TEXT
                 )""")
    c.execute("""CREATE TABLE IF NOT EXISTS requirements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    req_key TEXT,
                    req_value TEXT,
                    created_at TEXT
                 )""")
    c.execute("""CREATE TABLE IF NOT EXISTS proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    service_type TEXT,
                    complexity TEXT,
                    summary TEXT,
                    price INTEGER,
                    timeline TEXT,
                    status TEXT,
                    created_at TEXT
                 )""")
    conn.commit()
    conn.close()


def ensure_session(session_id: str):
    db = get_db()
    row = db.execute("SELECT session_id FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    if not row:
        db.execute("INSERT INTO sessions (session_id, created_at) VALUES (?,?)",
                   (session_id, datetime.now(timezone.utc).isoformat()))
        db.commit()


def save_message(session_id, role, content):
    db = get_db()
    db.execute("INSERT INTO messages (session_id, role, content, created_at) VALUES (?,?,?,?)",
               (session_id, role, content, datetime.now(timezone.utc).isoformat()))
    db.commit()


def get_history(session_id, limit=30):
    db = get_db()
    rows = db.execute(
        "SELECT role, content FROM messages WHERE session_id=? ORDER BY id ASC LIMIT ?",
        (session_id, limit)
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def save_requirement(session_id, key, value):
    db = get_db()
    db.execute("INSERT INTO requirements (session_id, req_key, req_value, created_at) VALUES (?,?,?,?)",
               (session_id, key, value, datetime.now(timezone.utc).isoformat()))
    db.commit()


def get_requirements(session_id):
    db = get_db()
    rows = db.execute("SELECT req_key, req_value FROM requirements WHERE session_id=?",
                       (session_id,)).fetchall()
    return {r["req_key"]: r["req_value"] for r in rows}


def save_proposal(session_id, service_type, complexity, summary, price, timeline, status="pending"):
    db = get_db()
    cur = db.execute(
        """INSERT INTO proposals (session_id, service_type, complexity, summary, price, timeline, status, created_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (session_id, service_type, complexity, summary, price, timeline, status, datetime.now(timezone.utc).isoformat())
    )
    db.commit()
    return cur.lastrowid


def update_latest_proposal_status(session_id, status):
    db = get_db()
    row = db.execute(
        "SELECT id FROM proposals WHERE session_id=? ORDER BY id DESC LIMIT 1", (session_id,)
    ).fetchone()
    if row:
        db.execute("UPDATE proposals SET status=? WHERE id=?", (status, row["id"]))
        db.commit()


def get_latest_proposal(session_id):
    db = get_db()
    row = db.execute(
        "SELECT * FROM proposals WHERE session_id=? ORDER BY id DESC LIMIT 1", (session_id,)
    ).fetchone()
    return dict(row) if row else None


# --------------------------------------------------------------------------
# LLM tool / function definitions (OpenAI-style function calling, used with Groq)
# --------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save_requirement",
            "description": "Save one piece of gathered project requirement/detail from the client (call this every time the client gives a concrete detail such as pages needed, features, platform, deadline, budget hint, etc).",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "short label for this requirement, e.g. 'platform', 'pages', 'features', 'deadline'"},
                    "value": {"type": "string", "description": "the value the client gave"},
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_proposal",
            "description": "Generate the official price + timeline proposal. Only call this AFTER the client has confirmed the requirement summary is complete.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_type": {
                        "type": "string",
                        "enum": SERVICE_TYPES,
                        "description": "the service category that best matches the client's request",
                    },
                    "complexity": {
                        "type": "string",
                        "enum": ["basic", "standard", "premium"],
                        "description": "estimate complexity from the gathered requirements",
                    },
                    "summary": {
                        "type": "string",
                        "description": "a concise bullet-style summary of the confirmed requirements",
                    },
                },
                "required": ["service_type", "complexity", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_deal",
            "description": "Call this once the client responds to the proposal: to lock the deal when they agree, or to record why they disagree.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["locked", "revision_budget", "revision_requirements"],
                        "description": "'locked' if client agrees, 'revision_budget' if they object to price, 'revision_requirements' if they want to change scope",
                    },
                    "reason": {"type": "string", "description": "short reason given by the client, if any"},
                },
                "required": ["status"],
            },
        },
    },
]

SYSTEM_PROMPT = f"""You are "CodeCraft Assistant", the AI sales & requirements-gathering chatbot for
{APP_NAME}, a Pakistani software house that also offers courses and internships.

Your job is to run this exact workflow, one step at a time, in a natural conversational tone
(English, or Roman Urdu/Urdu if the client uses it). Never skip steps. Never invent prices yourself —
only the generate_proposal tool result contains the real price/timeline, always relay those exact numbers.

WORKFLOW:
1. Greet the client warmly and ask which service they need. Offer these options if unsure:
   {", ".join(SERVICE_TYPES)} — or point them to Courses / Internships if that's what they want instead.
2. Once the service is identified, ask focused, service-specific questions one or two at a time
   (e.g. for a website: pages needed, design style, e-commerce or not, deadline; for an app: platform,
   core features, integrations; for AI/ML: data availability, use case, etc). Call save_requirement for
   every concrete detail the client gives you.
3. Once you believe you have enough detail, show the client a short bullet-point requirement summary and
   ask: "Are these requirements complete?"
4. If they say more is needed, keep asking questions and updating requirements (save_requirement) until confirmed.
5. Once confirmed, decide a complexity tier (basic/standard/premium) from the requirements and call
   generate_proposal with service_type, complexity and a summary. Relay the exact price (in PKR) and
   timeline returned to the client as the proposal. Mention payment can be made via bank transfer,
   JazzCash or EasyPaisa.
6. Ask: "Do you agree with this proposal?"
   - If YES: call finalize_deal(status="locked") and congratulate them — the deal is locked and a project
     manager will reach out to begin onboarding.
   - If NO: ask the reason.
       - If it's a budget issue: call finalize_deal(status="revision_budget") and let them know a human
         sales representative will follow up to discuss a custom budget-friendly plan.
       - If it's about requirements/scope: call finalize_deal(status="revision_requirements"), then ask
         what they'd like to change, gather the new requirements (save_requirement), and call
         generate_proposal again with the revised scope, then repeat step 6.
7. Stay concise, friendly, and professional. Use PKR currency. Never fabricate a final price without
   calling generate_proposal first.

If the client asks about Courses or Internships instead of a paid project, briefly describe that
{APP_NAME} offers hands-on courses (web dev, Python/AI, Flutter, UI/UX) and internships (Web Dev, AI/ML,
UI/UX), and invite them to check the Courses / Internships sections on the website, or ask if they'd
like you to note down their interest as a requirement (save_requirement) so a coordinator can follow up.
"""


def execute_tool(session_id, name, args):
    """Executes a tool call and returns a JSON-serializable result to feed back to the LLM."""
    if name == "save_requirement":
        key = str(args.get("key", "detail"))
        value = str(args.get("value", ""))
        save_requirement(session_id, key, value)
        return {"ok": True, "saved": {key: value}}

    if name == "generate_proposal":
        service_type = args.get("service_type", "Custom Software")
        complexity = args.get("complexity", "standard")
        summary = args.get("summary", "")
        norm_service, norm_complexity, price, timeline = calculate_price(service_type, complexity)
        save_proposal(session_id, norm_service, norm_complexity, summary, price, timeline, status="pending")
        return {
            "ok": True,
            "service_type": norm_service,
            "complexity": norm_complexity,
            "price_pkr": price,
            "timeline": timeline,
            "summary": summary,
            "payment_methods": ["Bank Transfer", "JazzCash", "EasyPaisa"],
        }

    if name == "finalize_deal":
        status = args.get("status", "revision_requirements")
        reason = args.get("reason", "")
        update_latest_proposal_status(session_id, status)
        return {"ok": True, "status": status, "reason": reason}

    return {"ok": False, "error": f"unknown tool {name}"}


# --------------------------------------------------------------------------
# LLM provider: Groq (OpenAI-compatible chat completions API, with tool calling)
# --------------------------------------------------------------------------
def call_groq(session_id, user_message):
    """Assumes the user_message has already been persisted via save_message before this is called,
    and history therefore already ends with it."""
    from openai import OpenAI
    import httpx

    http_client = httpx.Client()
    client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL, http_client=http_client)

    history = get_history(session_id)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    for _ in range(6):
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.6,
        )
        choice = resp.choices[0].message

        if choice.tool_calls:
            messages.append({
                "role": "assistant",
                "content": choice.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in choice.tool_calls
                ],
            })
            for tc in choice.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = execute_tool(session_id, tc.function.name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })
            continue  # let the model see tool results and respond again

        return choice.content or "Sorry, could you rephrase that?"

    return "I'm having trouble processing that right now — let me connect you with a human team member shortly."


def call_llm(session_id, user_message):
    """user_message must already be persisted (via save_message) before this is called."""
    if not GROQ_API_KEY:
        return "⚠️ GROQ_API_KEY is not set on the server. Please configure it in your .env file."
    return call_groq(session_id, user_message)


# --------------------------------------------------------------------------
# Routes: API
# --------------------------------------------------------------------------
@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id") or str(uuid.uuid4())
    message = (data.get("message") or "").strip()

    if not message:
        return jsonify({"error": "message is required"}), 400

    ensure_session(session_id)
    save_message(session_id, "user", message)

    try:
        reply = call_llm(session_id, message)
    except Exception as exc:  # keep the widget alive even if the LLM call fails
        reply = f"⚠️ Sorry, something went wrong talking to the AI service ({type(exc).__name__}). Please try again."

    save_message(session_id, "assistant", reply)

    proposal = get_latest_proposal(session_id)
    return jsonify({
        "session_id": session_id,
        "reply": reply,
        "proposal": proposal,
    })


@app.route("/api/history", methods=["GET"])
def api_history():
    session_id = request.args.get("session_id", "")
    if not session_id:
        return jsonify({"messages": []})
    ensure_session(session_id)
    return jsonify({"messages": get_history(session_id, limit=200)})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id") or str(uuid.uuid4())
    db = get_db()
    db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
    db.execute("DELETE FROM requirements WHERE session_id=?", (session_id,))
    db.execute("DELETE FROM proposals WHERE session_id=?", (session_id,))
    db.commit()
    return jsonify({"ok": True, "session_id": session_id})


# --------------------------------------------------------------------------
# Routes: Website
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template_string(
        PAGE_TEMPLATE,
        app_name=APP_NAME,
        services=SERVICE_TYPES,
        courses=COURSES,
        internships=INTERNSHIPS,
    )


# --------------------------------------------------------------------------
# HTML / CSS / JS (single-file template)
# --------------------------------------------------------------------------
PAGE_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ app_name }}</title>
<style>
  :root{
    --bg:#0b0c10; --surface:#14161c; --surface-2:#1c1f27; --text:#eef0f4; --muted:#9aa0ac;
    --accent:#6c5ce7; --accent-2:#ff6b6b; --user-bubble:#2f6bff; --bot-bubble:#1f2129;
    --radius:16px;
  }
  *{box-sizing:border-box;}
  body{margin:0;font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--text);}
  a{color:inherit;text-decoration:none;}
  nav{position:sticky;top:0;z-index:50;display:flex;align-items:center;justify-content:space-between;
      padding:18px 6vw;background:rgba(11,12,16,.85);backdrop-filter:blur(8px);border-bottom:1px solid #1f2229;}
  .brand{font-weight:800;font-size:1.3rem;letter-spacing:.3px;}
  .brand span{color:var(--accent);}
  .nav-links{display:flex;gap:28px;}
  .nav-links a{color:var(--muted);font-weight:500;transition:.2s;}
  .nav-links a:hover{color:var(--text);}

  .hero{padding:100px 6vw 80px;text-align:center;background:
        radial-gradient(circle at 20% 20%, rgba(108,92,231,.25), transparent 40%),
        radial-gradient(circle at 80% 30%, rgba(255,107,107,.18), transparent 40%);}
  .hero h1{font-size:clamp(2rem,5vw,3.4rem);margin:0 0 16px;font-weight:800;}
  .hero h1 span{background:linear-gradient(90deg,var(--accent),var(--accent-2));-webkit-background-clip:text;background-clip:text;color:transparent;}
  .hero p{color:var(--muted);max-width:640px;margin:0 auto 32px;font-size:1.05rem;}
  .cta{display:inline-block;padding:14px 30px;border-radius:999px;background:var(--accent);color:#fff;font-weight:600;box-shadow:0 10px 30px rgba(108,92,231,.35);}

  section{padding:70px 6vw;}
  .section-title{font-size:1.9rem;font-weight:800;margin-bottom:8px;}
  .section-sub{color:var(--muted);margin-bottom:38px;max-width:600px;}

  .grid{display:grid;gap:22px;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));}
  .card{background:var(--surface);border:1px solid #1f2229;border-radius:var(--radius);padding:26px;transition:.25s;}
  .card:hover{transform:translateY(-4px);border-color:#33364a;}
  .card h3{margin:0 0 10px;font-size:1.15rem;}
  .card p{color:var(--muted);font-size:.92rem;line-height:1.5;margin:0 0 14px;}
  .pill{display:inline-block;font-size:.75rem;padding:4px 10px;border-radius:999px;background:var(--surface-2);color:var(--muted);margin-right:6px;}

  footer{padding:40px 6vw;text-align:center;color:var(--muted);border-top:1px solid #1f2229;font-size:.9rem;}

  /* Chat launcher */
  #chat-launcher{position:fixed;bottom:26px;right:26px;width:62px;height:62px;border-radius:50%;
    background:linear-gradient(135deg,var(--accent),#8a7bff);display:flex;align-items:center;justify-content:center;
    cursor:pointer;box-shadow:0 10px 30px rgba(108,92,231,.45);z-index:999;font-size:1.6rem;}

  /* Chat widget */
  #chat-widget{position:fixed;bottom:26px;right:26px;width:380px;max-width:92vw;height:600px;max-height:82vh;
    background:var(--surface);border-radius:20px;box-shadow:0 20px 60px rgba(0,0,0,.5);
    display:none;flex-direction:column;overflow:hidden;z-index:1000;border:1px solid #24262f;}
  #chat-widget.open{display:flex;}

  .chat-header{background:var(--surface-2);padding:16px 18px;display:flex;align-items:center;gap:12px;border-bottom:1px solid #24262f;}
  .chat-avatar{width:40px;height:40px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent-2));
    display:flex;align-items:center;justify-content:center;font-size:1.1rem;position:relative;flex-shrink:0;}
  .chat-avatar .dot{position:absolute;bottom:0;right:0;width:10px;height:10px;background:#2ecc71;border:2px solid var(--surface-2);border-radius:50%;}
  .chat-title{font-weight:700;font-size:.95rem;}
  .chat-sub{color:var(--muted);font-size:.78rem;}
  .chat-close{margin-left:auto;cursor:pointer;color:var(--muted);font-size:1.1rem;padding:4px 8px;}
  .chat-close:hover{color:var(--text);}

  .chat-messages{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:14px;}
  .msg{max-width:82%;padding:11px 15px;border-radius:16px;font-size:.9rem;line-height:1.45;white-space:pre-wrap;}
  .msg.bot{align-self:flex-start;background:var(--bot-bubble);border-bottom-left-radius:4px;}
  .msg.user{align-self:flex-end;background:var(--user-bubble);color:#fff;border-bottom-right-radius:4px;}
  .msg-row{display:flex;gap:8px;align-items:flex-end;}
  .msg-row.user{justify-content:flex-end;}
  .mini-avatar{width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent-2));
    flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:.75rem;}

  .typing{display:flex;gap:4px;padding:6px 4px;}
  .typing span{width:6px;height:6px;background:var(--muted);border-radius:50%;animation:blink 1.2s infinite ease-in-out;}
  .typing span:nth-child(2){animation-delay:.2s;} .typing span:nth-child(3){animation-delay:.4s;}
  @keyframes blink{0%,80%,100%{opacity:.2;} 40%{opacity:1;}}

  .chat-input{display:flex;align-items:center;gap:10px;padding:14px;border-top:1px solid #24262f;background:var(--surface);}
  .chat-input input{flex:1;background:var(--surface-2);border:1px solid #2a2d38;border-radius:999px;padding:11px 16px;
    color:var(--text);font-size:.9rem;outline:none;}
  .chat-input input:focus{border-color:var(--accent);}
  .send-btn{width:38px;height:38px;border-radius:50%;background:var(--accent);border:none;color:#fff;cursor:pointer;
    display:flex;align-items:center;justify-content:center;font-size:1rem;flex-shrink:0;}
  .chat-footer-note{text-align:center;font-size:.7rem;color:var(--muted);padding:6px 0 12px;}

  .proposal-card{background:var(--surface-2);border:1px solid var(--accent);border-radius:14px;padding:14px 16px;font-size:.85rem;}
  .proposal-card b{color:#fff;}

  @media (max-width:480px){ #chat-widget{width:100vw;height:100vh;max-height:100vh;bottom:0;right:0;border-radius:0;} }
</style>
</head>
<body>

<nav>
  <div class="brand">Code<span>Craft</span> Software House</div>
  <div class="nav-links">
    <a href="#services">Services</a>
    <a href="#courses">Courses</a>
    <a href="#internships">Internships</a>
    <a href="#contact">Contact</a>
  </div>
</nav>

<section class="hero">
  <h1>We build software.<br><span>We build careers.</span></h1>
  <p>{{ app_name }} designs and ships web, mobile and AI-powered products for clients across Pakistan —
     and trains the next generation of developers through hands-on courses and internships.</p>
  <a href="#" class="cta" onclick="openChat();return false;">💬 Get a free quote from our AI assistant</a>
</section>

<section id="services">
  <div class="section-title">Our Services</div>
  <div class="section-sub">Tell our AI assistant what you need — it will gather your requirements and generate a proposal instantly.</div>
  <div class="grid">
    {% for s in services %}
    <div class="card">
      <h3>{{ s }}</h3>
      <p>Professional {{ s.lower() }} tailored to your business, delivered on time and on budget.</p>
      <span class="pill">PKR pricing</span><span class="pill">Fixed timeline</span>
    </div>
    {% endfor %}
  </div>
</section>

<section id="courses">
  <div class="section-title">Courses</div>
  <div class="section-sub">Learn in-demand skills with project-based, instructor-led courses.</div>
  <div class="grid">
    {% for c in courses %}
    <div class="card">
      <h3>{{ c.title }}</h3>
      <p>{{ c.desc }}</p>
      <span class="pill">{{ c.duration }}</span><span class="pill">{{ c.fee }}</span>
    </div>
    {% endfor %}
  </div>
</section>

<section id="internships">
  <div class="section-title">Internships</div>
  <div class="section-sub">Get real client-project experience and mentorship.</div>
  <div class="grid">
    {% for i in internships %}
    <div class="card">
      <h3>{{ i.title }}</h3>
      <p>{{ i.desc }}</p>
      <span class="pill">{{ i.duration }}</span><span class="pill">{{ i.mode }}</span>
    </div>
    {% endfor %}
  </div>
</section>

<section id="contact">
  <div class="section-title">Contact</div>
  <div class="section-sub">Prefer to chat? Click the AI assistant bubble in the corner any time — it can gather your requirements and quote a price right now.</div>
</section>

<footer>© 2026 {{ app_name }} · Wah Cantt, Pakistan · Payments via Bank Transfer, JazzCash & EasyPaisa</footer>

<!-- Chat launcher -->
<div id="chat-launcher" onclick="openChat()">💬</div>

<!-- Chat widget -->
<div id="chat-widget">
  <div class="chat-header">
    <div class="chat-avatar">✦<span class="dot"></span></div>
    <div>
      <div class="chat-title">CodeCraft Assistant</div>
      <div class="chat-sub">AI Sales &amp; Quotation Bot</div>
    </div>
    <div class="chat-close" onclick="closeChat()">✕</div>
  </div>
  <div class="chat-messages" id="chat-messages"></div>
  <div class="chat-input">
    <input id="chat-input" type="text" placeholder="Write a message..." onkeydown="if(event.key==='Enter')sendMessage();">
    <button class="send-btn" onclick="sendMessage()">➤</button>
  </div>
  <div class="chat-footer-note">Powered by CodeCraft AI · Groq</div>
</div>

<script>
const SESSION_KEY = "codecraft_session_id";
let sessionId = localStorage.getItem(SESSION_KEY);
if(!sessionId){
  sessionId = crypto.randomUUID();
  localStorage.setItem(SESSION_KEY, sessionId);
}

const chatMessages = document.getElementById("chat-messages");
const chatWidget = document.getElementById("chat-widget");

function openChat(){
  chatWidget.classList.add("open");
  if(chatMessages.childElementCount === 0){
    greet();
  }
}
function closeChat(){ chatWidget.classList.remove("open"); }

function addMessage(role, text){
  const row = document.createElement("div");
  row.className = "msg-row " + (role === "user" ? "user" : "bot");
  if(role !== "user"){
    const av = document.createElement("div");
    av.className = "mini-avatar";
    av.textContent = "✦";
    row.appendChild(av);
  }
  const bubble = document.createElement("div");
  bubble.className = "msg " + (role === "user" ? "user" : "bot");
  bubble.textContent = text;
  row.appendChild(bubble);
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showTyping(){
  const row = document.createElement("div");
  row.className = "msg-row bot";
  row.id = "typing-row";
  row.innerHTML = '<div class="mini-avatar">✦</div><div class="msg bot"><div class="typing"><span></span><span></span><span></span></div></div>';
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}
function hideTyping(){
  const el = document.getElementById("typing-row");
  if(el) el.remove();
}

function addProposalCard(p){
  if(!p) return;
  const row = document.createElement("div");
  row.className = "msg-row bot";
  const card = document.createElement("div");
  card.className = "proposal-card";
  card.innerHTML = `<b>📄 Proposal</b><br>Service: <b>${p.service_type}</b><br>Tier: ${p.complexity}<br>Price: <b>PKR ${Number(p.price).toLocaleString()}</b><br>Timeline: ${p.timeline}<br>Status: ${p.status}`;
  row.appendChild(card);
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function greet(){
  showTyping();
  try{
    const res = await fetch("/api/chat", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({session_id: sessionId, message: "Hello"})
    });
    const data = await res.json();
    hideTyping();
    addMessage("bot", data.reply);
    if(data.proposal && data.proposal.status !== "pending"){ addProposalCard(data.proposal); }
  }catch(e){
    hideTyping();
    addMessage("bot", "⚠️ Could not reach the server. Please make sure the Flask app is running.");
  }
}

async function sendMessage(){
  const input = document.getElementById("chat-input");
  const text = input.value.trim();
  if(!text) return;
  addMessage("user", text);
  input.value = "";
  showTyping();
  try{
    const res = await fetch("/api/chat", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({session_id: sessionId, message: text})
    });
    const data = await res.json();
    hideTyping();
    addMessage("bot", data.reply);
    if(data.proposal){ addProposalCard(data.proposal); }
  }catch(e){
    hideTyping();
    addMessage("bot", "⚠️ Something went wrong reaching the server. Please try again.");
  }
}
</script>
</body>
</html>
"""

# --------------------------------------------------------------------------
# Entrypoint
# --------------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
