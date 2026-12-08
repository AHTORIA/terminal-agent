from langgraph.graph import END, START, StateGraph

from .llm_client import LLMClient
from .memory import MemoryStore
from .nodes import Nodes
from .schema import AgentState


def after_model(state: AgentState) -> str:
    return "stop" if state.error else "continue"


def build_graph(model: LLMClient, store: MemoryStore):
    nodes = Nodes(model, store)
    graph = StateGraph(AgentState)
    graph.add_node("Planner", nodes.planner_node)
    graph.add_node("Memory", nodes.memory_node)
    graph.add_node("Executor", nodes.executor_node)
    graph.add_node("Critic", nodes.critic_node)
    graph.add_edge(START, "Planner")
    graph.add_conditional_edges("Planner", after_model, {"stop": END, "continue": "Memory"})
    graph.add_edge("Memory", "Executor")
    graph.add_conditional_edges("Executor", after_model, {"stop": END, "continue": "Critic"})
    graph.add_edge("Critic", END)
    return graph.compile()
