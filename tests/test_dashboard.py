import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_dashboard_renders_from_results_files():
    at = AppTest.from_file("../dashboard/streamlit_app.py", default_timeout=60).run()
    assert not at.exception
    assert "SYNTHETIC" in at.warning[0].value  # banner
    assert len(at.dataframe) >= 4  # leaderboard, per label, slices, errors
    lb = at.dataframe[0].value
    assert list(lb["recall"]) == sorted(lb["recall"], reverse=True)  # recall first
    assert "PHONE" in at.markdown[-1].value  # live demo found the phone number
