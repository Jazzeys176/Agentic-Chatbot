import os
from typing import TypedDict, Annotated, Sequence, List
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
import operator
from langchain_groq import ChatGroq
from src.ingestion import check_existing_vector_store
from sentence_transformers import CrossEncoder

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    query: str
    rag_enabled: bool
    retrieved_chunks: List[str]
    context: str
    kb_empty: bool
    model_name: str
    max_tokens: int

# Initialize Cross Encoder for reranking
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)

def retrieve_node(state: AgentState) -> dict:
    """Retrieve top chunks from Vector DB."""
    query = state["query"]
    vector_store = check_existing_vector_store()
    
    if not vector_store:
        return {"retrieved_chunks": [], "kb_empty": True}
        
    retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    docs = retriever.invoke(query)
    chunks = [doc.page_content for doc in docs]
    
    return {"retrieved_chunks": chunks, "kb_empty": False}

def rerank_node(state: AgentState) -> dict:
    """Rerank chunks using a Cross-Encoder."""
    query = state["query"]
    chunks = state.get("retrieved_chunks", [])
    
    if not chunks:
        return {"context": ""}
        
    # Pair query with each chunk
    pairs = [[query, chunk] for chunk in chunks]
    scores = cross_encoder.predict(pairs)
    
    # Sort by score descending
    scored_chunks = list(zip(scores, chunks))
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    
    # Take top 3-5
    top_chunks = [chunk for score, chunk in scored_chunks[:5]]
    context = "\n\n".join(top_chunks)
    
    return {"context": context, "retrieved_chunks": top_chunks}

def generate_node(state: AgentState) -> dict:
    """Generate response using ChatGroq. Enforce RAG context strictly if RAG is on."""
    query = state["query"]
    context = state.get("context", "")
    rag_enabled = state.get("rag_enabled", False)
    kb_empty = state.get("kb_empty", False)
    messages = state.get("messages", [])
    model_name = state.get("model_name", "llama-3.1-8b-instant")
    max_tokens = state.get("max_tokens", 1024)
    
    # Initialize the LLM with requested parameters
    llm = ChatGroq(model=model_name, max_tokens=max_tokens)
    
    system_prompt = ""
    if rag_enabled:
        if kb_empty:
            return {"messages": [SystemMessage(content="Information not found in the provided Knowledge Base because the Knowledge Base is empty. Please upload documents.")]}
        if not context.strip():
            return {"messages": [SystemMessage(content="Information not found in the provided Knowledge Base.")]}
            
        system_prompt = (
            "You are a helpful assistant. Use the following context to answer the user's question. "
            "If the answer cannot be found in the context, confidently state 'Information not found in the provided Knowledge Base.'\n\n"
            f"Context:\n{context}"
        )
    else:
        system_prompt = "You are a general-purpose AI assistant."
    
    chat_messages = [SystemMessage(content=system_prompt)]
    # Incorporate up to last 6 messages of history (omitting the very first ones if too long) for context window management
    if len(messages) > 6:
        chat_messages.extend(messages[-6:])
    else:
        chat_messages.extend(messages)
        
    response = llm.invoke(chat_messages)
    
    return {"messages": [response]}

def route_node(state: AgentState) -> str:
    """Route to retrieval or directly to generate."""
    if state.get("rag_enabled", False):
        return "retrieve"
    return "generate"

# Build the graph
workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("rerank", rerank_node)
workflow.add_node("generate", generate_node)

workflow.add_conditional_edges(
    START,
    route_node,
    {"retrieve": "retrieve", "generate": "generate"}
)

workflow.add_edge("retrieve", "rerank")
workflow.add_edge("rerank", "generate")
workflow.add_edge("generate", END)

# Compile using MemorySaver for session state
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

def invoke_graph(query: str, thread_id: str, rag_enabled: bool, model_name: str, max_tokens: int, chat_history: list = None):
    """Invoke the graph with a thread_id for state memory."""
    config = {"configurable": {"thread_id": thread_id}}
    
    messages = []
    if chat_history:
        for msg in chat_history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(SystemMessage(content=msg["content"]))
                
    messages.append(HumanMessage(content=query))
    
    state_input = {
        "query": query,
        "rag_enabled": rag_enabled,
        "model_name": model_name,
        "max_tokens": max_tokens,
        "messages": messages
    }
    
    result = app.invoke(state_input, config=config)
    return result
