# 🌀 Reflexion Agent with LangGraph, LangChain, & Stepfun

[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-v1.2.1-orange?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![LangChain](https://img.shields.io/badge/LangChain-v1.3.1-blue?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langchain)
[![NVIDIA NIM / Stepfun](https://img.shields.io/badge/LLM-Stepfun%203.5--Flash-green)](https://build.nvidia.com/)
[![Search](https://img.shields.io/badge/Search-Tavily%20API-teal)](https://tavily.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An advanced, production-ready implementation of the **Reflexion Agent Pattern** (adapted from [Shinn et al., 2023](https://arxiv.org/abs/2303.11366)) built using **LangGraph**, **LangChain**, and the high-performance **Stepfun 3.5-Flash** model hosted via **NVIDIA AI Endpoints**.

This agent uses a self-reflective loops framework to continuously refine, critique, and research information in multiple iterations, ensuring extremely accurate, cited, and high-quality responses to complex, multi-hop user queries.

---

## 🏗️ Reflexion Architecture Flow

The agent operates as a state machine managed by **LangGraph**. The following diagram visualizes the interactive self-reflection loop:

```mermaid
graph TD
    %% Node styling and definition
    Start([🚀 User Prompt]) --> AnswerQuestion
    
    AnswerQuestion["📝 AnswerQuestion (First Responder)<br>Generates initial draft, critique,<br>and tailored search queries"]
    AnswerQuestion --> Search
    
    Search["🔍 Search (Tavily Batch Search)<br>Executes search queries in parallel<br>to fetch missing facts"]
    Search --> ReviseAnswer
    
    ReviseAnswer["🔄 ReviseAnswer (Revisor)<br>Refines answer, addresses critiques,<br>and injects verified citations"]
    
    ReviseAnswer --> continue_or_stop{🔁 Continue Loop?}
    
    continue_or_stop -- "Tool Visits ≤ MAX_ITERATIONS (2)" --> Search
    continue_or_stop -- "Tool Visits > MAX_ITERATIONS" --> END([🏁 Final Answer])

    %% Styling configurations for modern high-contrast readability
    style Start fill:#f8fafc,stroke:#64748b,stroke-width:2px,color:#0f172a
    style END fill:#f8fafc,stroke:#64748b,stroke-width:2px,color:#0f172a
    style AnswerQuestion fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    style Search fill:#ecfdf5,stroke:#10b981,stroke-width:1.5px,color:#065f46
    style ReviseAnswer fill:#f5f3ff,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    style continue_or_stop fill:#fffbeb,stroke:#f59e0b,stroke-width:1.5px,color:#78350f
```

---

## 🌟 Key Features

*   **Self-Reflection Loop**: Rather than generating a single answer, the agent critiques its own work, identifying missing and superfluous details before compiling new research queries.
*   **Structured Pydantic Tool Outputs**: Enforces strict structured output formats using Pydantic models to guarantee consistent schemas for reflections, answers, and search queries.
*   **Parallel Batch Searching**: Uses Tavily's batch-query execution to fetch factual evidence for multiple search queries in parallel, minimizing network latency.
*   **Source Citation & Grounding**: Automatically injects numerical inline citations and compiles a reference catalog motivating the revised findings.
*   **LangGraph Orchestration**: Leverages LangGraph's StateGraph to manage state transition, looping logic, and context history with maximum robustness.

---

## 📂 Project Structure

```bash
reflexion-agent/
├── main.py            # Orchestrator setting up LangGraph StateGraph, nodes, and entrypoint execution
├── chains.py          # LLM Initialization (Stepfun via NVIDIA NIM) and prompt template pipelines
├── schemas.py         # Pydantic schemas enforcing output structure (Reflection, Answer, Revisions)
├── tools.py           # Tavily search tool wrapper wrapping parallel search queries
├── pyproject.toml     # Modern project configuration and dependency lock specifications
├── uv.lock            # Fast Python package manager (uv) lock file
├── .env.example       # Example environment file detailing necessary API keys
└── README.md          # Project documentation (this file)
```

---

## 🔧 Setup & Installation

This project utilizes `uv`—the blazing fast Python package installer and resolver. 

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/reflexion-agent.git
cd reflexion-agent
```

### 2. Install Dependencies
Initialize the virtual environment and install all dependencies in lock-step using `uv`:
```bash
# Installs Python dependencies in a local .venv virtualenv
uv sync
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```

Open `.env` and add your api credentials:
```env
# Enable LangSmith tracing (Highly Recommended for monitoring loops)
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=reflexion-agent

# Search & LLM Providers
TAVILY_API_KEY=your_tavily_search_api_key_here
NVIDIA_API_KEY=your_nvidia_ai_endpoints_api_key_here
```

---

## 🚀 How to Run

Execute the main reflex agent flow using `uv run`:

```bash
uv run main.py
```

### Flow Breakdown

1.  **Drafting**: The agent receives the prompt (e.g., *Write about AI-Powered SOC problem domain, list startups...*) and generates its initial answer, an honest critique of its knowledge gaps, and 1–3 specific research queries.
2.  **Searching**: The `execute_tools` node takes those search queries and issues a batch search using Tavily.
3.  **Refinement**: The `revisor` uses the newly compiled context, critiques the original answer, and writes a revised answer containing exact references.
4.  **Loop/End**: The conditional router check continues if under `MAX_ITERATIONS` (default: 2), or outputs the final polished result.

---

## 💡 Code Highlights & Deep-Dive

### 🛡️ Structured JSON Outputs (`schemas.py`)
To prevent LLM drift, we force the model to output a structured JSON schema. The model can only reply by executing custom tools defined as `AnswerQuestion` and `ReviseAnswer` models:

```python
class Reflection(BaseModel):
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field(description="Critique of what is superfluous")

class AnswerQuestion(BaseModel):
    answer: str = Field(description="~250 word detailed answer to the question.")
    reflection: Reflection = Field(description="Your reflection on the initial answer.")
    search_queries: List[str] = Field(
        description="1-3 search queries for researching improvements to address the critique of your current answer."
    )

class ReviseAnswer(AnswerQuestion):
    references: List[str] = Field(description="Citations motivating your updated answer.")
```

### 🔗 Parallel Tavily Search Node (`tools.py`)
We leverage Tavily's batch interface to execute search queries in parallel, minimizing roundtrip times across multiple hops:

```python
def search_with_tavily(search_queries: list[str], **kwargs):
    """Run search queries in parallel batch mode"""
    return tavily_tool.batch([{"query": query} for query in search_queries])
```

### 🕸️ State Machine Loops (`main.py`)
Using LangGraph's state graph, the loop cycles between stateful execution nodes based on a simple conditional edge router:

```python
def continue_or_stop(state: MessagesState) -> str:
    """Determine whether to continue or end based on iteration count."""
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state["messages"])
    if count_tool_visits > MAX_ITERATIONS:
        return END
    return "Search"
```

---

## 👥 References
*   **Reflexion Paper**: [Reflexion: Language Agents with Systematic Self-Feedback](https://arxiv.org/abs/2303.11366) by Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao.
*   **LangGraph Documentation**: [https://langchain-ai.github.io/langgraph/](https://langchain-ai.github.io/langgraph/)