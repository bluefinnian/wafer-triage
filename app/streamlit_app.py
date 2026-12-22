"""Entry point: the page menu. Each page is its own file and also runs on its own.
Run:  streamlit run app/streamlit_app.py
"""
import os
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))


def page(path, title, icon, url=None, **kw):
    return st.Page(os.path.join(HERE, path), title=title, icon=":material/%s:" % icon, url_path=url, **kw)


st.logo(os.path.join(HERE, "static", "logo.svg"), size="large", icon_image=os.path.join(HERE, "static", "mark.svg"))
st.navigation({
    "Wafer maps": [
        page("home.py", "Triage a batch", "lens_blur", default=True),
        page("views/0_Try_your_own_maps.py", "Try your own maps", "upload_file", "Try_your_own_maps"),
        page("views/1_Reviewer_workspace.py", "Reviewer workspace", "rate_review", "Reviewer_workspace"),
    ],
    "Fab line": [
        page("views/2_Trends.py", "Trends and alerts", "monitoring", "Trends"),
        page("views/4_Process_causes.py", "Process causes", "account_tree", "Process_causes"),
        page("views/3_Etch_sensors.py", "Etch sensors", "sensors", "Etch_sensors"),
    ],
}).run()
