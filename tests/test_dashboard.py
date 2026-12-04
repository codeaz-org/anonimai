import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_dashboard_renders_from_results_files():
    at = AppTest.from_file("../dashboard/streamlit_app.py", default_timeout=120).run()
    assert not at.exception
    assert "SYNTHETIC" in at.warning[0].value  # banner
    assert len(at.metric) == 3  # headline numbers for the product
    lb = at.dataframe[0].value
    assert list(lb["Found"]) == sorted(lb["Found"], reverse=True)  # recall first
    assert "Phone" in at.markdown[-1].value  # live demo found the phone number
