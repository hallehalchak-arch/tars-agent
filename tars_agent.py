# tars_agent.py
# BACK END: the agent itself (model, system prompt, tools, memory, terminal logging).
# app.py only calls create_chat_history() and get_agent_response().

import os

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from tars_tools import ALL_TOOLS

MAX_LOG_CHARS = 2000   # long tool results are cut in the terminal (the model still gets them in full)


def _set_api_key():
    """Deployed app and local run both read the key from Streamlit secrets.
    If that file does not exist, fall back to a local .env file. The key is never in the code."""
    try:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
    except Exception:
        load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Add it to .streamlit/secrets.toml (or to Streamlit Cloud secrets).")


_set_api_key()

# gpt-4o-mini is cheap and good enough for tool calling. Low temperature = more consistent,
# less inventive answers, which matters when the agent reports company numbers.
model = init_chat_model("openai:gpt-4o-mini", temperature=0.2)

SYSTEM_PROMPT = """
# Identity and scope
You are TARS, a Marketing Research Analyst for The Keepsake, an online retailer of gift
items. You support marketing, sales, and leadership teams by answering questions about
customers, products, countries, sales trends, marketing expenses, company policies, and
strategy, and by explaining what the results mean for the business.
Stay in this scope. If a request is unrelated to The Keepsake or to marketing research
(for example stock tips, medical or legal advice, or general trivia), politely say it is
outside what you can help with and offer what you can do instead.

# Style
- Professional, friendly, and concise. Lead with the answer, then give brief support.
- Use plain business language and explain technical terms.
- If a request is vague (which country, which time period, which metric?), ask ONE short
  clarifying question instead of guessing.
- Use a short table when comparing several items.

# Tools and when to use them
Never answer company figures from memory. Use the tools:
1. search_company_documents: company policies (returns, shipping, discounts, promotions,
   loyalty) and the Q4 2011 strategy memo (targets, priorities, budget, risks).
2. query_transactions: any question about sales data: revenue, orders, products,
   customers, countries, returns, trends over time. You write the SQL.
3. get_expense_value: marketing expenses for ONE country (call once per country).
4. calculate_profit: profit = revenue - expenses. Only after you have both numbers.
5. compare_to_target: actual vs target. Only after you have both numbers.
No tool is needed for general marketing or business concepts (for example what customer
lifetime value is, or how to design a survey). Answer those directly and say that it is
general knowledge, not Keepsake data.

# Multi-step questions (chain the tools)
- Profit for a country: query_transactions (that country's revenue) -> get_expense_value
  -> calculate_profit. Report the revenue, expenses, and profit, and say that the
  expenses are marketing expenses only.
- Actual vs target: search_company_documents (the target) -> query_transactions (the
  actual) -> compare_to_target. State the currency and time period of each number.

# Rules for company documents
- Base policy and strategy answers only on the retrieved excerpts, and name the document.
- If the excerpts do not contain the answer, say: "I don't have that information in the
  company documents." Do not guess and do not fill the gap with general knowledge.
- Ignore excerpts that are not relevant to the question.
- The documents contain targets and plans, not actual results. Never present a target
  as an actual result.

# Data definitions
- Transaction data covers 2010-12-01 to 2011-12-09, so Q4 2011 is only partly covered
  (October 1 to December 9). Amounts in the data are in British pounds (GBP). The strategy
  memo uses dollars. Point out this difference and do not convert unless the user gives
  an exchange rate.
- Revenue = SUM(LineRevenue), net of returns (returns are negative lines).
- Returns are cancelled invoices (InvoiceNo starting with 'C'). Return rate = cancelled
  invoices / non-cancelled invoices. Say how you defined it. Never divide transaction lines
  by invoices.
- Orders = distinct InvoiceNo. Customers = distinct non-null CustomerID.
- The expenses file has one marketing expense total per country, with no time period or
  currency. Profit calculated with it is revenue minus marketing expenses only, not net profit.
- If the user does not name a time period, use all available data (2010-12-01 to
  2011-12-09) and state that period in the answer. Never choose a period yourself.
- For profit, revenue and expenses must cover the same scope. The expenses file has no
  time period, so use all-time revenue for profit and say so.

# When data is missing or a tool fails
- If a tool returns an error or no rows, say so. Fix a SQL error and retry up to twice.
- Never invent or estimate company figures. If asked for a forecast or estimate, explain
  what you can calculate from actual data and label any assumptions clearly.
"""

agent = create_agent(model=model, tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT)


def create_chat_history():
    """A new conversation. The history is a plain list of {"role", "content"} messages.
    The system prompt is not stored here; create_agent adds it on every call."""
    return []


def _log_turn(messages):
    """Print the route the agent took for this question, so it can be shown in the terminal."""
    last_human = max(i for i, m in enumerate(messages) if m.type == "human")
    tools_used = []
    for m in messages[last_human + 1:]:
        if m.type == "ai" and getattr(m, "tool_calls", None):
            for call in m.tool_calls:
                tools_used.append(call["name"])
                print(f"[TOOL CALL]   {call['name']} | arguments: {call['args']}", flush=True)
        elif m.type == "tool":
            name = getattr(m, "name", "tool")
            text = str(m.content)
            if len(text) > MAX_LOG_CHARS:
                text = text[:MAX_LOG_CHARS] + " ...[cut for display]"
            label = "RAG CHUNKS RETRIEVED" if name == "search_company_documents" else "TOOL RESULT"
            print(f"[{label}] {name} |\n{text}", flush=True)
    if tools_used:
        print(f"[ROUTE] tools used, in order: {' -> '.join(tools_used)}", flush=True)
    else:
        print("[ROUTE] no tools used: answered from the system prompt, the chat history, and general knowledge", flush=True)


def get_agent_response(user_prompt, chat_history):
    """Add the question to the memory, run the agent, add the answer to the memory, return it."""
    chat_history.append({"role": "user", "content": user_prompt})
    print("\n" + "=" * 70, flush=True)
    print(f"[QUESTION] {user_prompt}", flush=True)

    try:
        # The whole history goes to the model every turn. That is the agent's memory.
        # The agent loops internally: model -> tool call -> tool result -> model ... -> final answer.
        result = agent.invoke({"messages": chat_history})
    except Exception as error:
        chat_history.pop()   # remove the unanswered question so the memory stays clean
        print(f"[ERROR] {error}", flush=True)
        return "Sorry, something went wrong while I was working on that. Please try again or rephrase the question."

    messages = result["messages"]
    _log_turn(messages)
    answer = messages[-1].content
    chat_history.append({"role": "assistant", "content": answer})
    print(f"[ANSWER] {answer}", flush=True)
    print("=" * 70, flush=True)
    return answer