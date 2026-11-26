"""ContextGuard's seven-page Streamlit research dashboard."""

import streamlit as st

st.set_page_config(
    page_title="ContextGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/overview.py", title="Overview", default=True),
    st.Page("pages/dataset_explorer.py", title="Dataset Explorer"),
    st.Page("pages/playground.py", title="Interactive Playground"),
    st.Page("pages/experiments.py", title="Experiments"),
    st.Page("pages/results.py", title="Results Dashboard"),
    st.Page("pages/case_inspector.py", title="Case Inspector"),
    st.Page("pages/methodology.py", title="Methodology"),
]

st.title("ContextGuard")
st.caption("Scope-Aware Context Management and LLM Privacy Evaluation")
navigation = st.navigation(pages)
navigation.run()
