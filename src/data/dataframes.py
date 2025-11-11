from functools import wraps
from typing import Callable
import pandas as pd
import polars as pl
import narwhals as nw
from duckdb import DuckDBPyConnection
from narwhals.typing import IntoDataFrame, DataFrameT
from src.data.loader import DataframeType


DataFrameFn = Callable[[IntoDataFrame], DataframeType]

types: dict[str, DataFrameFn] = {}


def register_df_exporter(name: str):
    def decorator(func: DataFrameFn):
        @wraps(func)
        def wrapper(*args, **kwargs) -> DataframeType:
            return func(*args, **kwargs)

        types[name] = wrapper
        return wrapper

    return decorator


@register_df_exporter("pandas")
def to_pandas(df: IntoDataFrame) -> pd.DataFrame:
    """Convert a dataframe to pandas."""
    return nw.from_native(df, pass_through=True).collect().to_pandas()

@register_df_exporter("polars")
def to_polars(df: IntoDataFrame):
    """Convert a dataframe to polars."""
    return nw.from_arrow(df, backend=pl).to_native()


def convert_df(type: str) -> Callable[[IntoDataFrame], DataframeType] | None:
    """Convert a dataframe to the appropriate type."""
    return types.get(type)    


def create_schema_df(db: DuckDBPyConnection) -> DataFrameT:
    """Create a schema dataframe from the database table schemas."""
    return (
        nw.from_native(db.sql("SHOW ALL TABLES"))
        .explode("column_names")
        .explode("column_types")
        .unique()
        .collect()
        )


def create_schema_str(schema_df: DataFrameT) -> str:
    prompt = "Use the table information below to create the query: "

    tables = schema_df.group_by("name")
    for key, group in tables:
        columns = group["column_names"].to_list()
        types = group["column_types"].to_list()
        prompt += """\nCREATE TABLE {} (
        {})
        """.format(
            key[0],
            " ".join(
                ["{} {}\n".format(col, type) for col, type in zip(columns, types)]
            ),
        )
    return prompt


def get_dataframe_type(df: DataframeType) -> str:
    return df.__class__.__module__.split(".")[0]
