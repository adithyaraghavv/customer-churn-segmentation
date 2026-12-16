from pathlib import Path

from streamlit.testing.v1 import AppTest

from churn import data


def test_app_renders_without_errors(monkeypatch, clean_df):
    monkeypatch.setattr(data, "load_data", lambda *a, **k: clean_df)
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert any("ROC-AUC" in m.label for m in at.metric)
