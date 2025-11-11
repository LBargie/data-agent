from pydantic_ai import Agent, ModelRetry, RunContext
from dataclasses import dataclass
from pydantic import BaseModel, Field
from duckdb import DuckDBPyConnection, Error as DuckDBError

from src.data.dataframes import (
    convert_df,
    create_schema_df,
    create_schema_str,
    get_dataframe_type,)
from src.data.loader import DataframeType
from src.models import get_model, MODELS


SYS_PROMPT = """You are a helpful AI assistant. Your job is to answer the user's question utilizing the available tools.

# Instructions:
Follow these instructions carefully to provide the best possible answer to the user's question.
1. You must generate a syntactically correct DuckDB SQL query to answer the user's question.
2. You must provide the name of the dataframe that the query was performed on.

# General Guidelines:
- If generating a SQL query with 'UPDATE' then also include 'SELECT' in the query after the 'UPDATE' query, e.g.:
'UPDATE table_name SET column_name = value; SELECT * FROM table_name;'
- If generating a SQL query for performing joins with 'JOIN' then always handle duplicate column names by using 'AS' to create column name aliases.
"""

@dataclass
class Deps:
    """Dependencies for the agent."""
    global_dfs: dict[str, DataframeType]
    db: DuckDBPyConnection


class Success(BaseModel):
    """Response when SQL could be successfully generated."""
    
    sql_query: str = Field(description="SQL query generated from user input")
    query_df: list[str] = Field(description="Name of the dataframe used in the SQL query")
    explanation: str = Field(description="Explanation of the SQL query, as markdown")


class InvalidRequest(BaseModel):
    """Response when the user input didn't include enough information to generate SQL."""

    error_message: str = Field(description="Error message explaining the issue")


Response = Success | InvalidRequest

def system_prompt(ctx: RunContext[Deps]) -> str:
    schema = create_schema_df(ctx.deps.db)
    return create_schema_str(schema)


def execute_sql(
    ctx: RunContext[Deps], response: Response
    ) -> Response | DataframeType | InvalidRequest:
    if isinstance(response, InvalidRequest):
        return response
    try: 
        result = ctx.deps.db.sql(response.sql_query.replace('"', "'"))
    except DuckDBError as e:
        raise ModelRetry(f"Error encountered when trying to execute generated SQL: {e}")

    # always return the first df name from the the query (even if there are multiple)
    df_name = response.query_df[0]
    
    dataframe_type = get_dataframe_type(ctx.deps.global_dfs.get(df_name))

    func = convert_df(dataframe_type)
    if func is None:
        print(f"Unknown dataframe type: {dataframe_type}")
        return result
    return func(result)


def create_agent() -> Agent:
    agent = Agent(
        model=get_model(models=MODELS),
        output_type=Response,
        deps_type=Deps,
        system_prompt=SYS_PROMPT,
)
    agent.system_prompt(system_prompt)
    agent.output_validator(execute_sql)
    return agent
