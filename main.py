from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, MessagesState, StateGraph

from nodes import run_agent_reasoning, tool_node

AGENT_REASONING_NODE = "agent_reasoning"
ACT = "act"
LAST = -1


def should_continue(state: MessagesState) -> bool:
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT


flow = StateGraph(MessagesState)
flow.add_node(AGENT_REASONING_NODE, run_agent_reasoning)
flow.set_entry_point(AGENT_REASONING_NODE)
flow.add_node(ACT, tool_node)

flow.add_conditional_edges(AGENT_REASONING_NODE, should_continue, {END: END, ACT: ACT})

flow.add_edge(ACT, AGENT_REASONING_NODE)

app = flow.compile()
app.get_graph().draw_mermaid_png(output_file_path="agent_reasoning_flow.png")


def main():
    print("Hello from langchain-langgraph!")

    response = app.invoke(
        {
            "messages": [
                (
                    "user",
                    "What is the current price of iphone 15? List it and then triple it.",
                )
            ]
        }
    )

    print(response["messages"][-1].content)


if __name__ == "__main__":
    main()
