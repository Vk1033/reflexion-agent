from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode
from langchain_core.tools import StructuredTool
from schemas import AnswerQuestion, ReviseAnswer

load_dotenv()

tavily_tool = TavilySearch(max_results=1)


def search_with_tavily(search_queries: list[str], **kwargs):
    """Run the queries"""
    return tavily_tool.batch([{"query": query} for query in search_queries])


execute_tools = ToolNode(
    [
        StructuredTool.from_function(search_with_tavily, name=AnswerQuestion.__name__),
        StructuredTool.from_function(search_with_tavily, name=ReviseAnswer.__name__),
    ]
)
