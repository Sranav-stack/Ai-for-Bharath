import streamlit as st
import pdfplumber
from groq import Groq
import json
import re
import pandas as pd
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="JudgeAid — Court Order Action Planner",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    padding: 2.5rem 2rem; border-radius: 16px;
    margin-bottom: 2rem; text-align: center; color: white;
}
.main-header h1 { font-size: 2.2rem; font-weight: 600; margin: 0; }
.main-header p  { font-size: 1rem; opacity: 0.75; margin: 0.5rem 0 0; }

.stat-card {
    background: #f8f9ff; border: 1px solid #e2e8ff;
    border-radius: 12px; padding: 1.2rem 1.5rem; text-align: center;
}
.stat-number { font-size: 2rem; font-weight: 600; color: #1a1a2e; }
.stat-label  { font-size: 0.82rem; color: #6b7280; margin-top: 0.2rem; }

.action-card {
    background: white; border: 1px solid #e5e7eb; border-radius: 12px;
    padding: 1.2rem 1.5rem; margin-bottom: 1rem;
    border-left: 4px solid #6366f1;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.action-card.petitioner  { border-left-color: #3b82f6; }
.action-card.respondent  { border-left-color: #ef4444; }
.action-card.registry    { border-left-color: #f59e0b; }
.action-card.lower-court { border-left-color: #10b981; }
.action-card.other       { border-left-color: #8b5cf6; }

.party-badge {
    display: inline-block; font-size: 0.72rem; font-weight: 600;
    padding: 3px 10px; border-radius: 20px;
    text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.5rem;
}
.badge-petitioner  { background: #dbeafe; color: #1d4ed8; }
.badge-respondent  { background: #fee2e2; color: #b91c1c; }
.badge-registry    { background: #fef3c7; color: #92400e; }
.badge-lower-court { background: #d1fae5; color: #065f46; }
.badge-other       { background: #ede9fe; color: #5b21b6; }

.action-text   { font-size: 0.95rem; font-weight: 500; color: #111827; margin: 0.4rem 0; }
.deadline-text { font-size: 0.82rem; color: #6b7280; margin-top: 0.4rem; }
.deadline-text span { font-weight: 500; color: #374151; }
.source-text {
    font-size: 0.78rem; color: #9ca3af; font-style: italic;
    margin-top: 0.5rem; padding-top: 0.5rem; border-top: 1px solid #f3f4f6;
}
.section-title {
    font-size: 1.1rem; font-weight: 600; color: #1a1a2e;
    margin: 1.5rem 0 1rem; padding-bottom: 0.5rem;
    border-bottom: 2px solid #f3f4f6;
}
.confidence-bar  { height: 4px; border-radius: 2px; background: #e5e7eb; margin-top: 6px; }
.confidence-fill { height: 4px; border-radius: 2px; background: #6366f1; }

.stButton > button {
    background: #1a1a2e !important; color: white !important;
    border: none !important; border-radius: 10px !important;
    padding: 0.6rem 2rem !important; font-size: 1rem !important;
    font-weight: 500 !important; width: 100%;
}
.stButton > button:hover { background: #0f3460 !important; }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helper: extract text from PDF ────────────────────────────────────────────
def extract_text_from_pdf(uploaded_file) -> str:
    text_pages = []
    with pdfplumber.open(uploaded_file) as pdf:
        for i, page in enumerate(pdf.pages):
            t = page.extract_text()
            if t:
                text_pages.append(f"[PAGE {i+1}]\n{t}")
    return "\n\n".join(text_pages)


# ── Helper: call Groq API ─────────────────────────────────────────────────────
def call_groq(prompt: str, api_key: str) -> str:
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=4000,
    )
    return response.choices[0].message.content.strip()


# ── Helper: extract action items ─────────────────────────────────────────────
def extract_action_items(judgment_text: str, api_key: str) -> list:
    prompt = f"""You are a legal AI assistant specializing in Indian court judgments.

Carefully read the following court judgment and extract EVERY actionable directive —
things that a party, the registry, or a lower court must DO as a result of this order.

For each action item, return a JSON object with these exact fields:
- "action": A clear 1-2 sentence plain-English description of what must be done
- "party": Who must do it — MUST be one of: "Petitioner", "Respondent", "Registry", "Lower Court", "Both Parties", "Other"
- "deadline": The exact deadline mentioned (e.g., "Within 4 weeks", "On or before 15 January 2025", "Next hearing date", "Immediately", "Not specified")
- "action_type": One of: "File Document", "Appear in Court", "Notify/Inform", "Pay Amount", "Produce Record", "Take Administrative Action", "Other"
- "source_sentence": The EXACT sentence or phrase from the judgment that contains this directive (keep it under 200 characters)
- "confidence": A number from 0.6 to 1.0 indicating your confidence this is a genuine action item
- "priority": One of: "High", "Medium", "Low"

Rules:
- Only extract genuine directives/orders, not background facts or arguments
- Include ALL parties obligations — petitioner, respondent, registry, lower court
- If a deadline is relative keep it as stated
- Return ONLY a valid JSON array. No explanation, no preamble, no markdown backticks.

Judgment text:
{judgment_text[:12000]}"""

    raw = call_groq(prompt, api_key)
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                return []
        return []


# ── Helper: generate summary ──────────────────────────────────────────────────
def generate_summary(judgment_text: str, api_key: str) -> dict:
    prompt = f"""Read this court judgment and return a JSON object with exactly these fields:
- "case_title": Case name/title
- "court": Name of the court
- "case_number": Case number if mentioned, else "Not mentioned"
- "judgment_date": Date of judgment if mentioned, else "Not mentioned"
- "case_type": Type of case (Civil Suit, Writ Petition, Criminal Appeal, etc.)
- "brief_summary": 2-3 sentence plain English summary of what the judgment decided
- "total_parties": Number of distinct parties involved

Return ONLY valid JSON. No preamble, no markdown backticks, no explanation.

Judgment:
{judgment_text[:4000]}"""

    raw = call_groq(prompt, api_key)
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(raw)
    except:
        return {
            "case_title": "Unable to extract", "court": "—",
            "case_number": "—", "judgment_date": "—", "case_type": "—",
            "brief_summary": "Summary extraction failed. Please review manually.",
            "total_parties": "—"
        }


# ── Helper: highlight source sentences ───────────────────────────────────────
def highlight_text(full_text: str, action_items: list) -> str:
    highlighted = full_text
    for item in action_items:
        src = item.get("source_sentence", "")
        if src and len(src) > 10:
            safe = re.escape(src[:80])
            highlighted = re.sub(
                f"({safe})",
                r'<mark style="background:#fef08a;padding:1px 2px;border-radius:3px;">\1</mark>',
                highlighted, count=1, flags=re.IGNORECASE
            )
    return highlighted


# ── Helper: CSV export ────────────────────────────────────────────────────────
def to_csv(action_items: list) -> bytes:
    rows = [{
        "S.No": i, "Party": a.get("party",""), "Action": a.get("action",""),
        "Deadline": a.get("deadline",""), "Action Type": a.get("action_type",""),
        "Priority": a.get("priority",""), "Confidence": a.get("confidence",""),
        "Source": a.get("source_sentence",""),
    } for i, a in enumerate(action_items, 1)]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


# ── Badge helpers ─────────────────────────────────────────────────────────────
def badge(party: str) -> str:
    cls_map = {
        "Petitioner": "petitioner", "Respondent": "respondent",
        "Registry": "registry", "Lower Court": "lower-court",
        "Both Parties": "other", "Other": "other",
    }
    return f'<span class="party-badge badge-{cls_map.get(party,"other")}">{party}</span>'

def priority_icon(p: str) -> str:
    return {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(p, "⚪")


# ════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>⚖️ JudgeAid</h1>
    <p>AI-Powered Court Order Action Planner &nbsp;·&nbsp; Theme 11 — Judiciary / Government</p>
</div>
""", unsafe_allow_html=True)

# ── API Key ───────────────────────────────────────────────────────────────────
with st.expander("🔑 Enter your Groq API Key", expanded=True):
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Free key from console.groq.com — works in India, no credit card needed"
    )
    if api_key:
        st.success("✓ API key configured")
    else:
        st.info("👉 Get your FREE Groq API key at → https://console.groq.com  (Works in India. No credit card.)")

st.markdown("---")

# ── Upload ────────────────────────────────────────────────────────────────────
st.markdown("### 📄 Upload Court Judgment PDF")
uploaded_file = st.file_uploader(
    "Drop a court judgment PDF here",
    type=["pdf"],
    help="Supports text-based PDFs from eCourts, High Courts, Supreme Court"
)

if uploaded_file and api_key:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyse_btn = st.button("⚡ Analyse Judgment", use_container_width=True)

    if analyse_btn:
        with st.spinner("📖 Extracting text from PDF..."):
            judgment_text = extract_text_from_pdf(uploaded_file)

        if not judgment_text.strip():
            st.error("Could not extract text. This may be a scanned PDF. Please try a text-based PDF.")
            st.stop()

        with st.spinner("🧠 Generating case summary..."):
            summary = generate_summary(judgment_text, api_key)

        with st.spinner("⚙️ Extracting all action items with AI... (10–20 seconds)"):
            action_items = extract_action_items(judgment_text, api_key)

        if not action_items:
            st.warning("No action items extracted. The document may not contain clear directives.")
            st.stop()

        st.session_state["action_items"]  = action_items
        st.session_state["summary"]       = summary
        st.session_state["judgment_text"] = judgment_text
        st.session_state["filename"]      = uploaded_file.name
        st.rerun()

elif uploaded_file and not api_key:
    st.warning("⬆️ Please enter your Groq API key above to continue.")

elif not uploaded_file:
    st.markdown("""
<div style="text-align:center;padding:4rem 2rem;color:#9ca3af;">
    <div style="font-size:3rem;margin-bottom:1rem;">📂</div>
    <div style="font-size:1.1rem;font-weight:500;color:#6b7280;">Upload a court judgment PDF to get started</div>
    <div style="font-size:0.85rem;margin-top:0.5rem;">
        Supports judgments from Indian High Courts, Supreme Court, and District Courts<br>
        Compatible with OpenNyAI / eCourts public dataset
    </div>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# RESULTS
# ════════════════════════════════════════════════════════════════════════════
if "action_items" in st.session_state:
    action_items  = st.session_state["action_items"]
    summary       = st.session_state["summary"]
    judgment_text = st.session_state["judgment_text"]

    st.markdown("---")
    st.markdown("### 📋 Case Summary")

    high_count  = sum(1 for a in action_items if a.get("priority") == "High")
    parties     = list(set(a.get("party","") for a in action_items))
    no_deadline = sum(1 for a in action_items if "not specified" in a.get("deadline","").lower())

    s1, s2, s3, s4 = st.columns(4)
    for col, num, label, color in [
        (s1, len(action_items), "Action Items Found", "#4f46e5"),
        (s2, high_count,        "High Priority",      "#ef4444"),
        (s3, len(parties),      "Parties Involved",   "#0891b2"),
        (s4, no_deadline,       "No Deadline Set",    "#f59e0b"),
    ]:
        with col:
            st.markdown(f"""<div class="stat-card">
                <div class="stat-number" style="color:{color}">{num}</div>
                <div class="stat-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    ci1, ci2 = st.columns(2)
    with ci1:
        st.markdown(f"**Case:** {summary.get('case_title','—')}")
        st.markdown(f"**Court:** {summary.get('court','—')}")
        st.markdown(f"**Case No.:** {summary.get('case_number','—')}")
    with ci2:
        st.markdown(f"**Date:** {summary.get('judgment_date','—')}")
        st.markdown(f"**Type:** {summary.get('case_type','—')}")

    st.info(f"📝 **Summary:** {summary.get('brief_summary','—')}")

    # ── Filters ───────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🎯 Action Plan")

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        all_parties = ["All"] + sorted(set(a.get("party","Other") for a in action_items))
        sel_party   = st.selectbox("Filter by Party", all_parties)
    with fc2:
        all_types = ["All"] + sorted(set(a.get("action_type","Other") for a in action_items))
        sel_type  = st.selectbox("Filter by Action Type", all_types)
    with fc3:
        sel_priority = st.selectbox("Filter by Priority", ["All","High","Medium","Low"])

    filtered = action_items
    if sel_party    != "All": filtered = [a for a in filtered if a.get("party")       == sel_party]
    if sel_type     != "All": filtered = [a for a in filtered if a.get("action_type") == sel_type]
    if sel_priority != "All": filtered = [a for a in filtered if a.get("priority")    == sel_priority]

    st.markdown(
        f"<p style='color:#6b7280;font-size:0.85rem'>Showing {len(filtered)} of {len(action_items)} action items</p>",
        unsafe_allow_html=True)

    # ── Two-pane layout ───────────────────────────────────────────────────────
    left_col, right_col = st.columns([3, 2])

    with left_col:
        st.markdown('<div class="section-title">Action Items</div>', unsafe_allow_html=True)
        for i, item in enumerate(filtered, 1):
            party     = item.get("party", "Other")
            party_cls = party.lower().replace(" ", "-")
            conf_pct  = int(float(item.get("confidence", 0.8)) * 100)
            source    = item.get("source_sentence", "")

            st.markdown(f"""
<div class="action-card {party_cls}">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;">
        <div>{badge(party)}</div>
        <div style="font-size:0.75rem;color:#9ca3af;">
            #{i} &nbsp; {priority_icon(item.get("priority","Medium"))} {item.get("priority","Medium")}
        </div>
    </div>
    <div class="action-text">{item.get("action","—")}</div>
    <div class="deadline-text">
        🕐 Deadline: <span>{item.get("deadline","Not specified")}</span>
        &nbsp;&nbsp; 📌 Type: <span>{item.get("action_type","Other")}</span>
    </div>
    <div class="confidence-bar">
        <div class="confidence-fill" style="width:{conf_pct}%"></div>
    </div>
    <div style="font-size:0.72rem;color:#9ca3af;margin-top:3px;">AI confidence: {conf_pct}%</div>
    {f'<div class="source-text">📖 Source: "{source}"</div>' if source else ''}
</div>""", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-title">Original Judgment</div>', unsafe_allow_html=True)
        highlighted  = highlight_text(judgment_text[:6000], action_items)
        display_text = highlighted.replace("\n", "<br>")
        st.markdown(f"""
<div style="background:#fafafa;border:1px solid #e5e7eb;border-radius:12px;
    padding:1.2rem;font-size:0.78rem;line-height:1.8;color:#374151;
    max-height:620px;overflow-y:auto;font-family:Georgia,serif;">
{display_text}
</div>
<p style='font-size:0.72rem;color:#9ca3af;margin-top:6px;'>
    Sentences highlighted in yellow are source references for extracted action items.
    {"(Showing first 6000 characters)" if len(judgment_text) > 6000 else ""}
</p>""", unsafe_allow_html=True)

    # ── Full table ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Full Action Table")
    df = pd.DataFrame([{
        "No.": i, "Party": a.get("party","—"), "Action": a.get("action","—"),
        "Deadline": a.get("deadline","—"), "Type": a.get("action_type","—"),
        "Priority": a.get("priority","—"),
    } for i, a in enumerate(action_items, 1)])
    st.dataframe(df, use_container_width=True, hide_index=True)

    # ── Downloads ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📥 Download Action Plan")
    dl1, dl2, dl3 = st.columns(3)

    with dl1:
        st.download_button("⬇️ Download CSV", data=to_csv(action_items),
            file_name=f"judgeaid_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv", use_container_width=True)
    with dl2:
        st.download_button("⬇️ Download JSON",
            data=json.dumps(action_items, indent=2).encode("utf-8"),
            file_name=f"judgeaid_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json", use_container_width=True)
    with dl3:
        lines = [
            "JUDGEAID — COURT ACTION PLAN REPORT",
            f"Generated : {datetime.now().strftime('%d %B %Y, %H:%M')}",
            f"File      : {st.session_state.get('filename','')}",
            "=" * 60,
            f"Case      : {summary.get('case_title','—')}",
            f"Court     : {summary.get('court','—')}",
            f"Case No.  : {summary.get('case_number','—')}",
            f"Date      : {summary.get('judgment_date','—')}",
            "", f"SUMMARY: {summary.get('brief_summary','—')}",
            "", f"TOTAL ACTION ITEMS: {len(action_items)}", "=" * 60, ""
        ]
        for i, a in enumerate(action_items, 1):
            lines += [
                f"{i}. [{a.get('party','—')}] — {a.get('priority','—')} Priority",
                f"   Action  : {a.get('action','—')}",
                f"   Deadline: {a.get('deadline','—')}",
                f"   Type    : {a.get('action_type','—')}",
                f"   Source  : {a.get('source_sentence','—')}", ""
            ]
        st.download_button("⬇️ Download Full Report",
            data="\n".join(lines).encode("utf-8"),
            file_name=f"judgeaid_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain", use_container_width=True)

    # ── Party breakdown ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 👥 Party-wise Breakdown")
    party_groups = {}
    for item in action_items:
        party_groups.setdefault(item.get("party","Other"), []).append(item)

    cols = st.columns(min(len(party_groups), 3))
    for i, (party, items) in enumerate(party_groups.items()):
        high = sum(1 for x in items if x.get("priority") == "High")
        with cols[i % 3]:
            st.markdown(f"""
<div style="background:white;border:1px solid #e5e7eb;border-radius:12px;
            padding:1rem 1.25rem;margin-bottom:1rem;">
    <div style="font-weight:600;font-size:0.95rem;color:#1a1a2e;">{party}</div>
    <div style="font-size:1.6rem;font-weight:600;color:#4f46e5;margin:0.4rem 0;">{len(items)}</div>
    <div style="font-size:0.78rem;color:#6b7280;">
        action items &nbsp;·&nbsp; {high} high priority
    </div>
</div>""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;font-size:0.78rem;color:#9ca3af;padding:1rem 0;">
    JudgeAid &nbsp;·&nbsp; Theme 11 — Judiciary / Government &nbsp;·&nbsp;
    Powered by Groq + LLaMA 3.3 70B &nbsp;·&nbsp;
    <em>Assistive tool only — does not replace judicial reasoning</em>
</div>
""", unsafe_allow_html=True)
