from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ml.complaints import clean
from ml.no_show import add_history
from ml.sales import WEEKLY, make_features, to_wide

ROOT = Path(__file__).resolve().parent.parent


def open_page(name):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    return at if name == "home" else at.switch_page(f"app_pages/{name}.py").run()


@pytest.mark.parametrize("page", ["home", "no_show", "complaints", "sales"])
def test_page_opens(page):
    at = open_page(page)
    assert not at.exception
    assert at.title


def test_no_show_history_raises_risk():
    at = open_page("no_show")
    before = int(at.metric[0].value.rstrip("%"))
    at.number_input[1].set_value(5)
    at.number_input[2].set_value(5).run()
    assert not at.exception
    assert int(at.metric[0].value.rstrip("%")) > before


def test_no_show_rejects_impossible_history():
    at = open_page("no_show")
    at.number_input[2].set_value(3).run()
    assert "cannot be more" in at.error[0].value


def test_complaint_is_routed_and_empty_text_is_handled():
    at = open_page("complaints")
    assert "Mortgages" in at.success[0].value
    at.text_area[0].set_value("").run()
    assert not at.exception and at.info


def test_sales_past_view():
    at = open_page("sales")
    at.segmented_control[0].set_value("Past test").run()
    assert not at.exception


def test_history_ignores_visits_not_finished_at_booking():
    d = pd.to_datetime
    df = pd.DataFrame({"PatientId": [1, 1, 1], "no_show": [1, 1, 0],
                       "scheduled": d(["2016-05-01", "2016-05-02", "2016-05-10"]),
                       "appointment": d(["2016-05-05", "2016-05-12", "2016-05-20"])})
    out = add_history(df)
    assert out["past_visits"].tolist() == [0, 0, 1]
    assert out["past_no_shows"].tolist() == [0, 0, 1]


def test_sales_features_never_see_the_future():
    wide = to_wide(pd.read_csv(WEEKLY, parse_dates=["week"], dtype={"code": str}))
    changed = wide.copy()
    changed.iloc[81:] = 999_999
    a, _ = make_features(wide, 80, 4)
    b, _ = make_features(changed, 80, 4)
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())


def test_clean_removes_masked_details():
    assert clean("On XX/XX/2015 I paid $27.00!") == "on i paid"
