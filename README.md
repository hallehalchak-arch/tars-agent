# TARS – AI Marketing Research Analyst

**[▶ Try the live app](https://tars-agent-fxrzkdsrbatryyocuf96app.streamlit.app/)**  ·  Built by Halle Wright

TARS is an AI agent that works as a marketing research analyst for **The Keepsake**, a fictional online gift retailer. A marketing or sales team member asks a question in plain English, for example *"Which 5 countries bring in the most revenue?"* or *"Can customers return personalized items?"*. TARS decides where to find the answer: it writes and runs SQL on the sales database, looks up marketing expenses, calculates profit, or searches the company documents. It then explains the result in business terms.

## The problem

Business teams often have simple data questions but must wait for an analyst to pull the numbers. TARS lets anyone get answers from the company's own data and documents without knowing SQL.

## What I built

- **An agent that chooses its own tools** (LangChain, GPT-4o-mini). For each question it decides whether to query the data, look up expenses, search documents, or answer from general knowledge, and it chains several steps when needed.
- **Text-to-SQL.** Plain-English questions become SQLite queries on about 540,000 transaction lines. The database is opened read-only, only `SELECT` queries are accepted, results are capped at 50 rows, and SQL errors are returned to the agent so it can correct its own query.
- **Retrieval-Augmented Generation (RAG).** The company policies and the Q4 2011 strategy memo are split into 500-character chunks, embedded, and stored in a FAISS vector index. Document search is a tool, so the agent only searches when a question is about policies or strategy.
- **Calculation tools.** `calculate_profit` and `compare_to_target` do the arithmetic in code instead of in the model.
- **Guardrails against made-up numbers.** The system prompt requires every company figure to come from a tool, defines the metrics (revenue, return rate, orders), and tells TARS to say so when the data or documents do not contain the answer.
- **A deployed Streamlit app** with conversation memory, example questions, and a new-conversation button.
- **Terminal logging** of every question: the tool calls and their arguments, what each tool returned, and the document chunks retrieved.

## Tools

| Tool | What it does |
|---|---|
| `query_transactions` | Runs a read-only SQL query on the sales database |
| `get_expense_value` | Looks up marketing expenses for one country |
| `calculate_profit` | Revenue minus expenses, plus margin |
| `compare_to_target` | Compares an actual figure with a target |
| `search_company_documents` | Retrieves the 3 most relevant chunks from the policy and strategy documents |

## How it works

```mermaid
flowchart LR
    U[User question] --> A[Streamlit app]
    A --> AG[TARS agent<br/>GPT-4o-mini + system prompt + chat history]
    AG -->|sales data| SQL[query_transactions<br/>SQLite]
    AG -->|expenses| EXP[get_expense_value<br/>CSV]
    AG -->|policies, targets| RAG[search_company_documents<br/>FAISS index]
    AG -->|math| CALC[calculate_profit<br/>compare_to_target]
    SQL --> AG
    EXP --> AG
    RAG --> AG
    CALC --> AG
    AG --> ANS[Answer in business terms]
```

**Tech stack:** Python · LangChain · OpenAI API (GPT-4o-mini, embeddings) · FAISS · SQLite · pandas · Streamlit

## Design decisions and what I learned


- **Chunk size changes what retrieval finds.** My first index used 150-character chunks. Retrieval returned bare headings and unrelated lines, so I moved to 500 characters with 100 overlap, which keeps a whole policy section together. I retrieve 3 chunks per search to cover a question that spans two sections without adding noise.
- **A tool must be registered and described in the system prompt.** In an earlier version, a profit question got "I don't have that data" because the profit tool was not registered and the prompt had no profit workflow. The prompt now spells out the chains (profit: revenue, then expenses, then profit).
- **Metrics need definitions.** An earlier return-rate answer divided transaction lines by invoices. The prompt and the SQL tool docstring now define a return as a cancelled invoice and require invoice-level counts on both sides.
- **RAG as a tool, not always-on.** Searching documents for every question added irrelevant text to data questions, so document search is now a tool the agent chooses.

## Limitations and next steps

- The expenses file has one total per country, with no time period or currency, so profit means revenue minus marketing expenses only.
- The sales data is in pounds and ends on 2011-12-09, while the strategy memo uses dollars, so comparisons need caveats.

## Run it locally

```bash
git clone https://github.com/hallehalchak-arch/tars-agent.git
cd tars-agent
pip install -r requirements.txt
```

Add your OpenAI API key to `.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY = "Your Open AI Key"

Then run `streamlit run app.py`.

To rebuild the document index after changing the PDFs in `rag_files/`, add the same key to a `.env` file (`OPENAI_API_KEY=...`) and run `python build_faiss_index.py`.

**Project files:** `app.py` (Streamlit interface) · `tars_agent.py` (agent, system prompt, memory, logging) · `tars_tools.py` (tools) · `build_faiss_index.py` (builds the vector index) · `faiss_index/` (vector index) · `rag_files/` (source PDFs) · `tool_files/` (transaction database and expenses CSV) · `images/` (logo and icon)

---

*Built as part of BSAN 400 at the University of Kansas, Fall 2026. The Keepsake is a fictional company; the data is for educational purposes.*
