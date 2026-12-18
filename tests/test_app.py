from pathlib import Path

import pytest

DEMO = Path(__file__).parents[1] / "demo"


@pytest.mark.skipif(
    not (DEMO / "nutriscore_tfidf.joblib").exists(), reason="fichiers de démo absents"
)
def test_application_en_mode_relecture(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ASSISTNUTRI_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("ASSISTNUTRI_BASE", str(DEMO / "produits_demo.parquet"))
    application = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"))
    application.run(timeout=120)
    assert not application.exception
    assert any("Mode relecture" in info.value for info in application.info)
    assert application.metric[0].value in list("ABCDE")
    assert len(application.dataframe) >= 1
