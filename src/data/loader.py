import importlib
import pandas as pd
import polars as pl
import duckdb


DataframeType = pd.DataFrame | pl.DataFrame

def process_global_dfs() -> dict[str, DataframeType]:
    """Load the dataframes from the current environment."""
    main_module = importlib.import_module("__main__")
    variables = vars(main_module)

    return {
        k: v
        for k, v in variables.items()
        if isinstance(v, DataframeType) and not k.startswith("_")
    }


def create_db(dataframes: dict[str, DataframeType]) -> duckdb.DuckDBPyConnection:
    """Load the dataframes into a duckdb connection."""
    conn = duckdb.connect(":memory:")

    for name, df in dataframes.items():
        conn.sql("CREATE TABLE {} AS SELECT * FROM df".format(name))

    return conn


def load_dataframes() -> duckdb.DuckDBPyConnection:
    """Load the dataframes from the current environment into a duckdb connection."""
    dfs = process_global_dfs()
    return create_db(dfs)
