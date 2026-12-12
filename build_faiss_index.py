"""
Build the vector index for the RAG part of TARS. Run this ONCE (and again only if the
documents or the settings change):  python build_faiss_index.py

Steps: load the PDFs -> split into chunks -> embed each chunk -> save a FAISS index.
Needs OPENAI_API_KEY in a local .env file (this script is not part of the deployed app).
"""
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "rag_files"
FAISS_INDEX_PATH = BASE_DIR / "faiss_index"

# Why these settings:
# The documents are about 3 pages of short bulleted sections. One section with its bullets
# (for example all four shipping options) is roughly 300-450 characters, so a chunk size of
# 500 keeps a whole section together. My first test used 150 characters, which cut sections
# into fragments and retrieved bare headings. The overlap of 100 keeps a bullet that falls on
# a chunk boundary whole in at least one chunk.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

print("Loading PDFs...")
documents = []
for pdf in sorted(PDF_FOLDER.glob("*.pdf")):
    pages = PyPDFLoader(str(pdf)).load()
    documents.extend(pages)
    print(f"  Loaded {pdf.name} ({len(pages)} pages)")
if not documents:
    raise SystemExit(f"No PDFs found in {PDF_FOLDER}")

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chunks = splitter.split_documents(documents)
print(f"\nCreated {len(chunks)} chunks")
for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {i} | {Path(chunk.metadata['source']).name} | page {chunk.metadata['page'] + 1} ---")
    print(chunk.page_content)

print("\nEmbedding the chunks and building the FAISS index...")
vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())
vectorstore.save_local(str(FAISS_INDEX_PATH))
print(f"\nDone. Index saved to {FAISS_INDEX_PATH} (index.faiss and index.pkl)")