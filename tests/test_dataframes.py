import duckdb
import pandas as pd
import polars as pl
import pytest
from src.data.dataframes import (
    convert_df, 
    to_pandas, 
    to_polars,
    create_schema_df,
)


def test_to_pandas():
    db = duckdb.sql("SELECT 1 as a, 2 as b")
    pandas_df = to_pandas(db)
    assert isinstance(pandas_df, pd.DataFrame)


def test_to_polars():
    db = duckdb.sql("SELECT 1 as a, 2 as b")
    polars_df = to_polars(db)
    assert isinstance(polars_df, pl.DataFrame)


def test_convert_pandas():
    func = convert_df("pandas")
    assert func.__name__ == "to_pandas"


def test_convert_polars():
    func = convert_df("polars")
    assert func.__name__ == "to_polars"


def test_create_schema_df():
    conn = duckdb.connect(":memory:")
    conn.sql("CREATE TABLE test (id INT, value TEXT)")
    schema_df = create_schema_df(conn)
    assert "name" in schema_df.columns
    assert "column_names" in schema_df.columns
    assert "column_types" in schema_df.columns


if __name__ == "__main__":
    pytest.main()
