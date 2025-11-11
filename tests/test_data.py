from src.data.loader import process_global_dfs, create_db, load_dataframes
import pandas as pd
import pytest

df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

def test_process_global_dfs():
    dfs = process_global_dfs()
    assert "df" in list(dfs.keys())
    assert isinstance(dfs["df"], pd.DataFrame)
    assert dfs["df"].equals(df)


def test_create_db():
    dfs = {"df": df}
    conn = create_db(dfs)
    result = conn.execute("SELECT * FROM df").fetchall()
    assert result == [(1, 4), (2, 5), (3, 6)]


def test_load_dataframes():
    conn = load_dataframes()
    result = conn.execute("SELECT * FROM df").fetchall()
    assert result == [(1, 4), (2, 5), (3, 6)]


if __name__ == "__main__":
    pytest.main()
