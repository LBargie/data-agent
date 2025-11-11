from abc import ABC, abstractmethod
from duckdb import DuckDBPyRelation
from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.run import AgentRunResult
from src.agent import InvalidRequest, Deps, create_agent
from src.data.loader import DataframeType, process_global_dfs, load_dataframes


class DataAgentBase(ABC):
    @abstractmethod
    def query(self, question: str) -> DataframeType | DuckDBPyRelation | InvalidRequest:
        pass


def create_agent_deps() -> Deps:
    return Deps(
        global_dfs=process_global_dfs(),
        db=load_dataframes(),
    )


class DataAgent(DataAgentBase):
    def __init__(self, agent: Agent | None = None):
        self.agent = agent or create_agent()
        self.run_result = None
        self.sql_query = None

    def query(self, question: str) -> DataframeType | DuckDBPyRelation | InvalidRequest:
        self.run_result = self._call(prompt=question, deps=create_agent_deps())
        self.sql_query = self.get_last_sql_query(self.run_result)
        return self.run_result.output

    def _call(self, prompt: str, deps: Deps, **kwargs) -> AgentRunResult:
        return self.agent.run_sync(user_prompt=prompt, deps=deps, **kwargs)

    def get_last_sql_query(self, result: AgentRunResult) -> str:
        parts = [res.parts for res in result.all_messages()]
        tool_message = [tool for part in parts for tool in part if isinstance(tool, ToolCallPart)]
        return tool_message[0].args.get("sql_query", "No SQL query generated.")
