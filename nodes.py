from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from react import llm, tools

SYSTEM_MESSAGE = "You are a helpful assistant that can use tools to answer questions. Use the tools when necessary to find information or perform calculations."


def run_agent_reasoning(state: MessagesState) -> MessagesState:
    """
    Run the agent reasoning node.
    """

    response = llm.invoke([SystemMessage(content=SYSTEM_MESSAGE), *state["messages"]])

    return {"messages": [response]}


tool_node = ToolNode(tools=tools)
