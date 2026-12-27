import pandas as pd
import pytest

from eval.eval import compare_df, compare_query_results


@pytest.mark.parametrize(
    "gold, generated, expected",
    [
        ("SELECT 7 AS a, 7 AS b", "SELECT 7 AS a", (False, False)),
        ("SELECT 7 AS a", "SELECT 7 AS a, 7 AS b", (False, True)),
        ("SELECT 7 AS a", "SELECT 7 AS a, 7 AS a", (False, True)),
        ("SELECT 7 AS a", "SELECT 7 AS a WHERE 0", (False, False)),
        ("SELECT NULL AS a", "SELECT -99999 AS a", (False, False)),
        ("SELECT NULL AS a", "SELECT NULL AS b", (True, True)),
        ("SELECT 7 AS a", "SELECT 7 AS a UNION ALL SELECT 7", (True, True)),
    ],
)
def test_sqlite_result_equality(tmp_path, gold, generated, expected):
    result = compare_query_results(
        query_gold=gold,
        query_gen=generated,
        db_name="results",
        db_type="sqlite",
        db_creds={"path_to_folder": tmp_path.as_posix() + "/"},
        question="Which values are present?",
        query_category="basic",
    )
    assert result == expected


def test_missing_values_must_match_at_the_same_positions():
    gold = pd.DataFrame({"a": [1, pd.NA]}, dtype="Int64")
    generated = pd.DataFrame({"a": [1.0, None]})
    assert compare_df(gold, generated, "basic", "")
    generated.loc[1, "a"] = -99999
    assert not compare_df(gold, generated, "basic", "")
