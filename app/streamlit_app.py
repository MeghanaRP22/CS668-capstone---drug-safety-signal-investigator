"""Drug Safety Signal Investigator - web page (DSI-13, Stage 1).

Run on your laptop:   streamlit run app/streamlit_app.py

What the page does, top to bottom:
    1. You type a drug, a side effect (MedDRA terms) and a date ("as of").
    2. Stage 1 (code, no AI): 2x2 table from FAERS -> PRR, ROR + 95% CI, chi-square -> flags.
    3. Evidence the agents will use: reports per year, label check, PubMed papers.
    4. Stage 2 (button): the full multi-agent investigation (LangGraph workflow in dsi/graph.py):
       Label, Data and Literature agents -> Supervisor report -> Critic checks -> verdict.
       Needs Ollama running on the laptop.
All data come through the SAME functions our MCP tools use, with the same time lock.
"""
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# Our code lives in src/dsi. Streamlit does not know that, so we tell Python where to look.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsi import llm  # noqa: E402
from dsi.connectors.faers import FaersClient  # noqa: E402
from dsi.connectors.labels import LabelClient  # noqa: E402
from dsi.connectors.literature import PubMedClient  # noqa: E402
from dsi.mcp_servers import faers_trend, label_check  # noqa: E402
from dsi.graph import investigate  # noqa: E402
from dsi.stats.disproportionality import evaluate  # noqa: E402

# API keys: on Streamlit Cloud they come from "Secrets"; on the laptop from .env. Never in GitHub.
for key in ("OPENFDA_API_KEY", "NCBI_API_KEY"):
    try:
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = st.secrets[key]
    except Exception:  # no secrets file on the laptop - that is fine
        pass


# --------------------------------------------------------------------------- #
# Data functions. @st.cache_data = remember the answer, so the same question
# does not call openFDA / PubMed again (faster, and saves our daily API limit).
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def get_stats(drug: str, terms: tuple[str, ...], as_of: str) -> dict:
    t = FaersClient().two_by_two(drug, list(terms), as_of)
    return evaluate(t.a, t.b, t.c, t.d).to_dict()


@st.cache_data(show_spinner=False)
def get_trend(drug: str, terms: tuple[str, ...], as_of: str) -> dict:
    return faers_trend(FaersClient(), as_of, drug, list(terms), as_of)


@st.cache_data(show_spinner=False)
def get_label(drug: str, terms: tuple[str, ...], as_of: str) -> dict:
    return label_check(LabelClient(), as_of, drug, list(terms), as_of)


@st.cache_data(show_spinner=False)
def get_papers(drug: str, terms: tuple[str, ...], as_of: str) -> dict:
    return PubMedClient().evidence(drug, list(terms), as_of, limit=5)


def fmt(x, digits=2):
    """Show a number nicely, or a dash if it could not be computed (a zero cell)."""
    return "-" if x is None else f"{x:.{digits}f}"


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Drug Safety Signal Investigator", layout="wide")
st.title("Drug Safety Signal Investigator")
st.caption("CS668 Analytics Capstone, Pace University. Research prototype: results are "
           "hypotheses for expert review, not medical advice.")

with st.sidebar:
    st.header("Question")
    drug = st.text_input("Drug (generic name)", "ciprofloxacin")
    terms_text = st.text_input("Side effect (MedDRA terms, comma-separated)", "AORTIC ANEURYSM")
    as_of_date = st.date_input("As of (time lock)", date(2017, 12, 31),
                               min_value=date(2004, 1, 1), max_value=date.today())
    model = st.selectbox("Model for the agents", ["qwen2.5:3b", "dsi-qwen"],
                         format_func=lambda m: {"qwen2.5:3b": "Qwen2.5-3B (base)",
                                                "dsi-qwen": "Qwen2.5-3B (fine-tuned)"}[m])
    run = st.button("Run screening", type="primary")
    st.caption("Only data available on the 'as of' date are used, like going back in time.")

# Streamlit re-runs the page on every click, so remember that screening was started.
if run:
    st.session_state["screened"] = True
if not st.session_state.get("screened"):
    st.info("Enter a drug, a side effect and a date on the left, then press **Run screening**.")
    st.stop()

drug = drug.strip().lower()
terms = tuple(t.strip().upper() for t in terms_text.split(",") if t.strip())
as_of = as_of_date.strftime("%Y%m%d")
if not drug or not terms:
    st.error("Please enter a drug and at least one side-effect term.")
    st.stop()

# ---- Stage 1: statistics ---------------------------------------------------
st.subheader("Stage 1: Statistical screening (FAERS)")
try:
    with st.spinner("Counting FAERS reports..."):
        s = get_stats(drug, terms, as_of)
except Exception as exc:
    st.error(f"Could not reach openFDA: {exc}")
    st.stop()

if s["a"] + s["b"] == 0:
    st.warning(f"No FAERS reports found for '{drug}' by {as_of_date}. Check the spelling (generic name).")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reports (drug + event)", s["a"])
c2.metric("PRR", fmt(s["prr"]))
c3.metric("ROR (95% CI)", fmt(s["ror"]), f"{fmt(s['ror_low'])} to {fmt(s['ror_high'])}", delta_color="off")
c4.metric("Chi-square", fmt(s["chi2"], 1))

flag = lambda ok: "Flag" if ok else "No flag"  # noqa: E731
st.write(f"**B1 Evans** (PRR >= 2, chi-square >= 4, at least 3 reports): {flag(s['b1_evans'])}  \n"
         f"**B2 ROR-CI** (lower 95% limit > 1, at least 3 reports): {flag(s['b2_ror_ci'])}")
if s["combined"]:
    st.success("Signal flagged (B1 or B2). Stage 2 agents would now investigate it.")
else:
    st.info("Not flagged by the statistical baselines.")

with st.expander("See the 2x2 table"):
    st.table(pd.DataFrame({"Event": [s["a"], s["c"]], "All other events": [s["b"], s["d"]]},
                          index=["This drug", "All other drugs"]))

# ---- Evidence the agents will use ---------------------------------------------
st.subheader("Evidence for the investigation")
tab_trend, tab_label, tab_lit = st.tabs(["Reports per year", "Drug label", "Literature"])

with tab_trend:
    with st.spinner("Counting reports per year..."):
        trend = get_trend(drug, terms, as_of)
    if "error" in trend:
        st.error(trend["error"])
    else:
        df = pd.DataFrame(trend["by_year"]).set_index("year")
        st.bar_chart(df["reports"])
        st.caption(f"Evidence ID: {trend['evidence_id']}")

with tab_label:
    with st.spinner("Checking the label in force on that date..."):
        lab = get_label(drug, terms, as_of)
    if "error" in lab:
        st.error(lab["error"])
    elif not lab["label_found"]:
        st.warning("No label version found for this drug on that date.")
    else:
        st.write(f"Label version published **{lab['label_version_published']}** was in force on {as_of_date}.")
        st.table(pd.DataFrame(lab["terms"]).rename(columns={"term": "Term", "on_label": "On the label?"}))
        st.caption(f"Evidence ID: {lab['evidence_id']}")

with tab_lit:
    with st.spinner("Searching PubMed..."):
        try:
            lit = get_papers(drug, terms, as_of)
        except Exception as exc:
            lit = {"error": str(exc)}
    if "error" in lit:
        st.error(lit["error"])
    else:
        st.write(f"**{lit['total_found']}** papers in PubMed by {as_of_date}. Top 5:")
        for a in lit["articles"]:
            st.markdown(f"- **{a['title']}** ({a['journal']}, {a['year']}) "
                        f"[{a['evidence_id']}](https://pubmed.ncbi.nlm.nih.gov/{a['pmid']}/)")


# ---- Stage 2: the multi-agent investigation -----------------------------------
st.subheader("Stage 2: Multi-agent investigation")
st.caption("Orchestrator (LangGraph): Label agent -> Data agent -> Literature agent -> "
           "Supervisor writes a cited report -> Critic checks it with code (max 3 drafts, then a code fallback).")

CATEGORY_TEXT = {"new_signal": "New signal", "known": "Known risk (on the label)",
                 "insufficient_evidence": "Insufficient evidence"}
key = (drug, terms, as_of, model)

if st.button("Run the agent team", type="primary"):
    os.environ["DSI_MODEL"] = model            # the agents read the model name at each call
    if not llm.is_available():
        st.error(f"Ollama is not running or the model '{model}' is not downloaded. "
                 "Open the Ollama app and try again.")
        st.stop()
    with st.spinner("The agents are working (about 1 to 3 minutes)..."):
        try:
            st.session_state["agent_result"] = (key, investigate(drug, ", ".join(terms).lower(),
                                                                 list(terms), as_of))
        except Exception as exc:
            st.error(f"The investigation could not finish: {exc}")
            st.stop()

saved = st.session_state.get("agent_result")
if not saved or saved[0] != key:
    st.info("Press **Run the agent team** to investigate this case with the agents.")
    st.stop()
r = saved[1]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Verdict", CATEGORY_TEXT.get(r["category"], r["category"]))
m2.metric("Report written by", "AI Supervisor" if r["finalized_by"] == "model" else "Code fallback")
m3.metric("Rewrites", r["revisions"])
m4.metric("Critic's final check", "Passed" if r["final_check_passed"] else "Failed")

st.markdown("**Report** (every sentence cites evidence)")
st.success(r["report"] or "(no report)")

col_a, col_b = st.columns(2)
with col_a:
    st.markdown("**Workflow, step by step**")
    st.markdown("\n".join(f"{n}. `{line}`" for n, line in enumerate(r["log"], 1)))
with col_b:
    st.markdown("**Evidence store**")
    st.markdown("\n".join(f"- {e}" for e in r["evidence"]))

problems = [p for p in r["critic_problems"] if p]
if problems or r["warnings"]:
    with st.expander("Critic notes"):
        for n, p in enumerate(problems, 1):
            st.write(f"Draft {n}: " + "; ".join(p))
        for w in r["warnings"]:
            st.write(f"Warning (model check, not blocking): {w}")
if r.get("saved_to"):
    st.caption(f"Full audit trail saved to {r['saved_to']}")
