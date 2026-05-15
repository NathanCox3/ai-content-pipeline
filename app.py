"""Easy Streamlit interface for the AI content pipeline."""

import asyncio

import streamlit as st

from main import PipelineError, run_pipeline


def run_async_pipeline(article: str) -> dict:
    """Run the async pipeline from Streamlit's normal button flow."""
    return asyncio.run(run_pipeline(article))


def score_value(result: dict, output_name: str) -> int | str:
    """Get an overall score while staying tolerant of unusual model JSON."""
    return result["quality_scores"].get(output_name, {}).get("overall", "N/A")


st.set_page_config(
    page_title="AI Content Pipeline",
    page_icon="AI",
    layout="wide",
)

st.title("AI Content Pipeline")
st.caption(
    "Paste an article. A fixed workflow extracts facts, generates outputs in "
    "parallel, scores them, and picks the best result. No agents are used."
)

with st.expander("Workflow steps", expanded=False):
    st.write("1. Extract key facts from the article")
    st.write("2. Generate X, LinkedIn, and summary outputs in parallel")
    st.write("3. Score the outputs and pick the best one")

article = st.text_area(
    "Paste an article",
    value="",
    height=300,
    placeholder="Paste the full article text here. The workflow runs automatically after the text is entered.",
)

article = article.strip()
last_article = st.session_state.get("last_processed_article")

if article and article != last_article:
    try:
        with st.spinner("Running the workflow..."):
            st.session_state["pipeline_result"] = run_async_pipeline(article)
            st.session_state["last_processed_article"] = article
    except PipelineError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")

result = st.session_state.get("pipeline_result")

if not result:
    st.info("Paste an article above to automatically run the workflow.")
    st.stop()

best = result["selected_best_output"]
best_name = best["name"]

st.subheader("Best Output")
st.success(f"{best_name.title()} was selected")
st.write(best["output"]["content"])
st.caption(result["why_it_was_chosen"])

st.subheader("Scores")
score_cols = st.columns(3)
for column, output_name in zip(score_cols, ["tweet", "linkedin", "summary"]):
    column.metric(output_name.title(), f"{score_value(result, output_name)}/10")

tab_outputs, tab_facts, tab_scores, tab_json = st.tabs(
    ["Outputs", "Facts", "Scores", "Raw JSON"]
)

with tab_outputs:
    outputs = result["generated_outputs"]
    for output_name in ["tweet", "linkedin", "summary"]:
        output = outputs[output_name]
        with st.container(border=True):
            st.markdown(f"### {output_name.title()}")
            st.write(output["content"])

with tab_facts:
    facts = result["extracted_facts"]
    st.markdown(f"### {facts.get('headline', 'Extracted Facts')}")
    st.write(facts.get("main_event", ""))

    left, right = st.columns(2)
    with left:
        st.markdown("#### Key Points")
        for point in facts.get("key_points", []):
            st.write(f"- {point}")
    with right:
        st.markdown("#### Unresolved Issues")
        for issue in facts.get("unresolved_issues", []):
            st.write(f"- {issue}")

    st.markdown("#### Topics")
    st.write(", ".join(facts.get("topics", [])))

with tab_scores:
    for output_name, scores in result["quality_scores"].items():
        with st.container(border=True):
            st.markdown(f"### {output_name.title()}")
            cols = st.columns(5)
            for col, key in zip(
                cols,
                ["factuality", "clarity", "audience_fit", "usefulness", "overall"],
            ):
                col.metric(key.replace("_", " ").title(), f"{scores.get(key, 'N/A')}/10")

with tab_json:
    st.json(result)
