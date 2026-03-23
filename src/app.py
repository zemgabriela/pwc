import streamlit as st
from pathlib import Path

# Get the directory where this file is located
app_dir = Path(__file__).parent

default_page = st.Page(str(app_dir / "pages/default_page.py"), title="Main App", icon="🏠", default=True)
documentation_page = st.Page(str(app_dir / "pages/documentation_page.py"), title="Documentation Q&A", icon="🤖", default=False)

pg = st.navigation([default_page, documentation_page])
pg.run()
