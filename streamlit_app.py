"""Compatibility launcher for the Streamlit frontend.

The production UI lives in frontend/streamlit_app.py. This file lets existing
commands such as `streamlit run streamlit_app.py` continue to work.
"""

from frontend.streamlit_app import main


if __name__ == "__main__":
    main()
