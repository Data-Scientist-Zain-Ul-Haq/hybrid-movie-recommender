"""Smoke tests for the Streamlit UI (headless, no browser needed)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def _cards(at):
    return any("hm-card" in m.value for m in at.markdown)


def test_first_load(app):
    assert not app.exception
    assert [t.label for t in app.tabs][:2] == ["For an existing user", "For a new user"]
    assert _cards(app)


def test_table_view_and_filters():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.radio(key="view").set_value("Table").run()
    assert not at.exception
    at.radio(key="view").set_value("Cards").run()
    at.multiselect(key="genre_inc").set_value(["Sci-Fi"]).run()
    assert not at.exception and _cards(at)
    at.text_input(key="title_query").set_value("zzzzqq").run()
    assert not at.exception and at.warning


def test_presets_and_appearance():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox(key="preset").select("Hidden gems: lesser-known movies").run()
    assert not at.exception and at.session_state["gamma"] == 0.0
    at.selectbox(key="accent").select("Ocean").run()
    at.toggle(key="hide_chrome").set_value(True).run()
    assert not at.exception


def test_new_user_and_compare():
    at = AppTest.from_file(APP, default_timeout=180).run()
    [b for b in at.button if b.label == "Crime / thriller fan"][0].click().run()
    assert not at.exception and len(at.session_state["new_movies"]) >= 5
    [r for r in at.radio if r.label == "Whose taste?"][0].set_value("My new-user profile").run()
    assert not at.exception
