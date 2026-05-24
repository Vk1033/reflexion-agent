from langgraph.graph import StateGraph, END, MessagesState
from tools import execute_tools
from chains import first_responder, revisor
from langchain_core.messages import AIMessage, ToolMessage

MAX_ITERATIONS = 2


def continue_or_stop(state: MessagesState) -> str:
    """Determine whether to continue or end based on iteration count."""
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state["messages"])
    num_iterations = count_tool_visits
    if num_iterations > MAX_ITERATIONS:
        return END
    return "Search"


def answer_question(state: MessagesState) -> MessagesState:
    """Answer the question."""
    response = first_responder.invoke({"messages": state["messages"]})
    return {"messages": response}


def revise_answer(state: MessagesState) -> MessagesState:
    """Revise the answer based on the search results."""
    response = revisor.invoke({"messages": state["messages"]})
    return {"messages": response}


graph = StateGraph(MessagesState)
graph.add_node("AnswerQuestion", answer_question)
graph.add_node("ReviseAnswer", revise_answer)
graph.add_node("Search", execute_tools)

graph.set_entry_point("AnswerQuestion")
graph.add_edge("AnswerQuestion", "Search")
graph.add_edge("Search", "ReviseAnswer")
graph.add_conditional_edges(
    "ReviseAnswer",
    continue_or_stop,
    ["Search", END],
)
app = graph.compile()

print(app.get_graph().draw_mermaid())


res = app.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Write about AI-Powered SOC / autonomous soc problem domain, list startups that do that and raised capital.",
            }
        ]
    }
)
# Extract the final answer from the last message with tool calls
last_message = res["messages"][-1]
if isinstance(last_message, AIMessage) and last_message.tool_calls:
    print(last_message.tool_calls[0]["args"]["answer"])
print(res)
