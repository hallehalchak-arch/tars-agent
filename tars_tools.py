# tars_tools.py
# All of TARS's tools. Each tool is a normal Python function with the @tool decorator.
# The LLM never sees the code. It only sees the function name, the type-hinted
# parameters, and the docstring, so the DOCSTRING is what decides when a tool gets used.

from pathlib import Path
import sqlite3

import pandas as pd
from langchain.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Paths are built from this file's location (not from my computer's folders),
# so the same code works locally and on Streamlit Cloud.
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "tool_files" / "company.db"
EXPENSES_PATH = BASE_DIR / "tool_files" / "keepsake_expenses.csv"
FAISS_PATH = BASE_DIR / "faiss_index"

MAX_ROWS = 50   # cap on rows a SQL result can return, so one query cannot flood the model
RAG_K = 3       # number of document chunks retrieved per search (see build_faiss_index.py)

# Common ways people name a country, mapped to the names used in the data
COUNTRY_ALIASES = {
    "uk": "United Kingdom", "great britain": "United Kingdom", "england": "United Kingdom",
    "us": "USA", "united states": "USA", "united states of america": "USA",
    "ireland": "EIRE", "south africa": "RSA", "uae": "United Arab Emirates",
}

_vectorstore = None  # loaded the first time a document search is needed


def _get_vectorstore():
    """Load the FAISS index once and reuse it (loading on every question would be slow)."""
    global _vectorstore
    if _vectorstore is None:
        # allow_dangerous_deserialization is needed because index.pkl is a pickle file.
        # It is safe here because I built that file myself.
        _vectorstore = FAISS.load_local(
            str(FAISS_PATH), OpenAIEmbeddings(), allow_dangerous_deserialization=True
        )
    return _vectorstore


@tool
def search_company_documents(query: str) -> str:
    """
    Search The Keepsake's internal documents: the company policies (returns, shipping,
    discounts, promotions, loyalty program) and the Q4 2011 strategy memo (revenue and
    customer targets, strategic priorities, marketing budget, risks).

    Use this tool for questions about policies, targets, plans, or priorities.
    Do NOT use it for actual sales figures, revenue, customers, or expenses
    (use query_transactions or get_expense_value), or for general business knowledge.

    Input: query, a short phrase describing the information needed
    (for example "return policy personalized items" or "Q4 revenue target").
    Returns the 3 most similar text excerpts with their source document and page.
    Some excerpts may be irrelevant. If none of them answers the question, tell the
    user the documents do not contain the answer.
    """
    try:
        results = _get_vectorstore().similarity_search_with_score(query, k=RAG_K)
    except Exception as e:
        return f"Document search failed: {e}"
    if not results:
        return "No document excerpts were found."

    parts = []
    for i, (doc, distance) in enumerate(results, start=1):
        source = Path(doc.metadata.get("source", "unknown")).name
        page = doc.metadata.get("page")
        page_text = f", page {page + 1}" if isinstance(page, int) else ""
        # lower distance = more similar to the query
        parts.append(f"[Excerpt {i} | {source}{page_text} | distance {float(distance):.3f}]\n{doc.page_content}")
    return "\n\n".join(parts)


@tool
def query_transactions(sql_query: str) -> str:
    """
    Run a read-only SQLite query on The Keepsake's sales transactions and return the rows.
    Use this tool for questions about revenue, orders, quantities, products, customers,
    countries, returns, or trends over time, because the numbers must come from the data.
    Do NOT use it for policies or targets (use search_company_documents) or for
    marketing expenses (use get_expense_value).

    The database has one table, raw_transactions, with columns:
    InvoiceNo (TEXT), StockCode (TEXT), Description (TEXT), Quantity (INTEGER),
    InvoiceDate (TEXT, format 'YYYY-MM-DD HH:MM:SS'), UnitPrice (REAL, in pounds),
    CustomerID (REAL, can be NULL), Country (TEXT, for example 'United Kingdom', 'EIRE'),
    LineRevenue (REAL, Quantity * UnitPrice).

    Definitions:
    - Revenue = SUM(LineRevenue). Returns are negative lines, so this is net of returns.
    - Cancelled invoices (returns) have an InvoiceNo that starts with 'C'.
    - Orders = COUNT(DISTINCT InvoiceNo). Customers = COUNT(DISTINCT CustomerID) with CustomerID IS NOT NULL.
    - Data covers 2010-12-01 to 2011-12-09. Only filter by date when the user names a
      period (for example InvoiceDate >= '2011-10-01' for Q4 2011). If no period is named,
      use all the data and say so.
    - Return rate = cancelled invoices / NON-cancelled invoices. Use exactly:
      SELECT ROUND(100.0 * COUNT(DISTINCT CASE WHEN InvoiceNo LIKE 'C%' THEN InvoiceNo END)
      / COUNT(DISTINCT CASE WHEN InvoiceNo NOT LIKE 'C%' THEN InvoiceNo END), 1)
      FROM raw_transactions   (add a WHERE date filter only if a period was requested)

    Input: sql_query, ONE SELECT statement. Results are limited to 50 rows, so aggregate
    (SUM, COUNT, AVG, GROUP BY) or use ORDER BY and LIMIT instead of listing raw rows.
    If the tool returns an error message, read it, fix the query, and try again.
    """
    sql = sql_query.strip().rstrip(";").strip()
    if not sql.upper().startswith(("SELECT", "WITH")):
        return "Error: only read-only SELECT queries are allowed. Rewrite the query as a SELECT statement."
    if ";" in sql:
        return "Error: send one SQL statement at a time (no semicolons inside the query)."

    conn = None
    try:
        # mode=ro opens the database read-only, so even a bad query cannot change the data
        conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
        df = pd.read_sql_query(sql, conn)
    except Exception as e:
        # Return the error to the model (instead of crashing) so it can fix its own query
        return f"Query error: {e}. Check the table and column names and the SQLite syntax, then try again."
    finally:
        if conn is not None:
            conn.close()

    if df.empty:
        return "The query ran but returned no rows."
    note = ""
    if len(df) > MAX_ROWS:
        note = f"\n(Showing the first {MAX_ROWS} of {len(df)} rows. Aggregate or add LIMIT to see less.)"
        df = df.head(MAX_ROWS)
    return df.to_string(index=False) + note


@tool
def get_expense_value(country: str) -> str:
    """
    Look up The Keepsake's marketing expenses for ONE country from the expenses file.
    Use this tool when the user asks for the expenses or marketing spend of a single
    country, or when you need the expenses to calculate profit for a country.
    Do NOT use it for more than one country at a time (call it once per country),
    and do NOT use it for revenue or sales (use query_transactions).

    Input: country, the country name as used in the sales data (for example
    'Germany', 'United Kingdom', 'EIRE'). Common aliases such as 'UK' are accepted.
    Returns the expense total for that country. If the country is not in the file,
    returns a message listing the valid country names.
    """
    name = COUNTRY_ALIASES.get(country.strip().lower(), country.strip())
    try:
        data = pd.read_csv(EXPENSES_PATH)
    except Exception as e:
        return f"Could not read the expenses file: {e}"

    match = data[data["country"].str.lower() == name.lower()]
    if match.empty:
        valid = ", ".join(sorted(data["country"]))
        return f"Invalid country name '{country}'. Valid countries are: {valid}."
    row = match.iloc[0]
    return (f"Marketing expenses for {row['country']}: {float(row['expenses']):,.2f} "
            "(one total per country; the file gives no currency or time period).")


@tool
def calculate_profit(revenue: float, expenses: float) -> str:
    """
    Calculate profit = revenue minus expenses, and the profit margin.
    Use this tool whenever the user asks for the profit of a country or of the company.

    IMPORTANT: do not call this tool until you already have BOTH numbers from real data:
    1. Get the revenue with query_transactions (for a country, SUM(LineRevenue) WHERE Country = ...).
    2. Get the expenses with get_expense_value for the same country.
    3. Then call this tool with those two numbers. Never guess either number.

    Inputs: revenue (number), expenses (number). Returns the profit, the margin, and a
    reminder that the expenses are marketing expenses only.
    """
    profit = revenue - expenses
    margin = f"{profit / revenue * 100:.1f}%" if revenue else "not defined (revenue is zero)"
    return (f"Profit = revenue {revenue:,.2f} - expenses {expenses:,.2f} = {profit:,.2f}. "
            f"Margin on revenue: {margin}. Note: the expenses used are marketing expenses only.")


@tool
def compare_to_target(actual: float, target: float) -> str:
    """
    Compare an actual figure with a target and report the difference and the percent of
    the target reached. Use this tool when the user asks whether the company is on track,
    ahead of, or behind a target or goal (for example the revenue target in the Q4 strategy memo).

    IMPORTANT: get the target first with search_company_documents and the actual figure
    with query_transactions. Do not call this tool with guessed numbers.
    Do NOT use it to calculate profit (use calculate_profit).

    Inputs: actual (number), target (number). Returns the difference and percent of target.
    """
    if target == 0:
        return "Error: the target is zero, so a percentage comparison is not defined."
    difference = actual - target
    status = "above" if difference > 0 else "below" if difference < 0 else "exactly at"
    return (f"Actual {actual:,.2f} vs target {target:,.2f}: difference {difference:,.2f}, "
            f"{actual / target * 100:.1f}% of target ({status} target). "
            "Make sure both numbers use the same currency, time period, and definition.")


# The list that tars_agent.py registers with the agent.
# A tool that is not in this list does not exist as far as the agent is concerned.
ALL_TOOLS = [search_company_documents, query_transactions, get_expense_value,
             calculate_profit, compare_to_target]