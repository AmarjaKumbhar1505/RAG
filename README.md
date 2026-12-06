# Utility Bill RAG Assistant

Ask plain-English questions about a 58-page enterprise electricity bill and get answers taken from the bill itself.

```
Ask your utility billing question: What is the total amount for CHILD-007?

Using account metadata filter: CHILD-007

========== FINAL RAG ANSWER ==========
The total amount for account CHILD-007 is Rs. 23,458.26.
```

The project is a complete **Retrieval-Augmented Generation (RAG)** pipeline. It turns a PDF into searchable chunks, stores them in a vector database, finds the chunks relevant to a question and has an LLM answer using only those chunks.

---

## What is RAG, and why use it here?

An LLM on its own has never seen your bill. If you paste all 58 pages into every question, each question is slow and expensive, and the model may miss the one account you asked about.

RAG splits the work into two parts:

1. **Retrieve.** Find the small part of the document that answers the question, for example the one page about `CHILD-007`.
2. **Generate.** Give only that text to the LLM and tell it to answer from it and nothing else.

The LLM writes the sentence, but the facts come from your document.

---

## The scenario

A company (parent account `PARENT-1001`) receives one consolidated electricity bill for **November 2026** covering **100 sub-accounts** (`CHILD-001` … `CHILD-100`) at 10 sites in Maharashtra: Pune Plant, Mumbai Office, Nashik Unit and others.

The bill is a 58-page PDF:

| Pages | Content |
|---|---|
| 1 | Cover page |
| 2–… | Consolidated billing summary table |
| … | One detail section per child account: meter readings, peak/off-peak units, charges, tax, total |
| 56–58 | Tariff rules, charge definitions, reconciliation notes |

The data is **synthetic**. `generate_bill.py` creates it with a fixed random seed, so it's identical every run. It also saves the same numbers as JSON/CSV, which you can use to check the RAG answers.

---

## Pipeline

```
 ┌─────────────────┐   ┌────────────────┐   ┌───────────────┐   ┌────────────────┐
 │ 1. Generate     │──▶│ 2. Extract     │──▶│ 3. Chunk      │──▶│ 4. Embed       │
 │ synthetic bill  │   │ text per page  │   │ by account /  │   │ + store in     │
 │ (PDF + JSON)    │   │ (PyMuPDF)      │   │ by section    │   │ ChromaDB       │
 └─────────────────┘   └────────────────┘   └───────────────┘   └───────┬────────┘
                                                                        │
          OFFLINE: run once to build the knowledge base                 │
 ───────────────────────────────────────────────────────────────────────┼──────────
          ONLINE: runs for every question                               ▼
 ┌─────────────────┐   ┌────────────────┐   ┌───────────────────────────────────┐
 │ User question   │──▶│ 5. Retrieve    │──▶│ 6. Generate answer                │
 │                 │   │ relevant chunks│   │ (Groq LLM, context-only prompt)   │
 └─────────────────┘   └────────────────┘   └───────────────────────────────────┘
```

### Step 1 – Generate the bill · `src/ingestion/generate_bill.py`
Creates 100 child accounts with random meter readings, then calculates each bill:

- 60% of units are **peak** (₹10/kWh), 40% **off-peak** (₹6/kWh)
- **Fuel charge** ₹1.20/kWh, **fixed charge** ₹250, **regulatory fee** ₹100
- **Tax** 5% of the subtotal

It writes the PDF with ReportLab to `data/raw/` and the same data as `utility_bills.json` / `.csv` to `data/processed/`.

### Step 2 – Extract text · `src/ingestion/extract_bill.py`
Opens the PDF with PyMuPDF and saves each page's text with its page number to `extracted_pages.json`. The PDF is digital, not scanned, so no OCR is needed. `scripts/inspect_pdf.py` confirms this by counting the text on each page.

### Step 3 – Chunk · `src/ingestion/chunk_bill.py`
**Chunking** means splitting a document into pieces that are retrieved as units, and it's the most important design decision in a RAG system. This project chunks by **document structure, not by a fixed character count**:

- **One chunk per child account.** Every page from `Account: CHILD-007 - Pune Plant` until the next account heading becomes one chunk, so one account's data is never split across chunks.
- **One chunk per section page** for the cover, billing summary, tariff rules, charge definitions and reconciliation notes. These are detected by each page's first line.
- Repeated page headers are removed before chunking.

Each chunk carries **metadata** (`account_id`, `location`, `section`, `page_numbers`), which Step 5 uses for filtering. Output: 108 chunks in `account_chunks.json`.

### Step 4 – Embed and store · `src/indexing/embed_chunks.py`
An **embedding** is a list of numbers (here 384 of them) representing what a piece of text means. Texts with similar meaning get similar numbers.

- The model is `all-MiniLM-L6-v2` (sentence-transformers). It is small, fast, runs locally and needs no API key.
- Each chunk's text, embedding and metadata go into a persistent **ChromaDB** collection named `utility_bill_accounts` in `chroma_db/`.
- The script uses `upsert`, so re-running it updates the stored chunks instead of duplicating them.

### Step 5 – Retrieve · `src/rag/retrieve_chunks.py`
Pure vector search does badly on exact IDs: `CHILD-007` and `CHILD-070` look almost the same to an embedding model. So retrieval uses a **hybrid router**:

| The question mentions… | Strategy | Example |
|---|---|---|
| An account ID (`CHILD-\d{3}`) | **Exact metadata filter** on `account_id` | "Total amount for CHILD-007?" |
| A known location name | **Metadata filter** on `location` (returns all 10 accounts at that site) | "Total consumption of Pune Plant?" |
| Neither | **Semantic search**: embed the question, return the 5 nearest chunks | "What is the peak tariff rate?" |

When you run this file directly, it also adds up the kWh for location queries in plain Python, without the LLM, so you can check the LLM's totals.

### Step 6 – Generate · `src/rag/generate_answer.py`
Joins the retrieved chunks into a `CONTEXT` block and sends it to **Groq** (`openai/gpt-oss-120b`) with this instruction:

> Answer the user's question using **only** the context provided. If the answer is not available in the context, clearly say so.

Setting `temperature=0.2` keeps answers factual and consistent between runs.

### `app.py` – the chat entry point
Asks for a question, then runs Step 5 and Step 6 and prints the answer.

---

## Project structure

```
utility-ai-project/
├── app.py                      # Entry point: ask a question, get a RAG answer
├── requirements.txt
├── .env.example                # Template for your API key
├── .gitignore
│
├── src/
│   ├── config.py               # All paths, model names and settings in one place
│   ├── ingestion/              # Building the data (offline)
│   │   ├── generate_bill.py    #   Step 1: synthetic PDF + ground-truth JSON/CSV
│   │   ├── extract_bill.py     #   Step 2: PDF → text per page
│   │   └── chunk_bill.py       #   Step 3: pages → account/section chunks
│   ├── indexing/
│   │   └── embed_chunks.py     #   Step 4: chunks → embeddings → ChromaDB
│   └── rag/                    # Answering questions (online)
│       ├── retrieve_chunks.py  #   Step 5: hybrid retrieval
│       └── generate_answer.py  #   Step 6: LLM answer from context
│
├── scripts/                    # Diagnostics, not part of the pipeline
│   ├── inspect_pdf.py          #   Checks each page has extractable text
│   └── test_groq.py            #   Checks the Groq API key/model works
│
├── data/
│   ├── raw/                    # utility_summary_bill.pdf
│   └── processed/              # extracted_pages.json, account_chunks.json,
│                               # utility_bills.json / .csv (ground truth)
└── chroma_db/                  # Vector database (generated, git-ignored)
```

All paths come from `src/config.py` and are built from the project root, so the scripts work from any folder. To change the LLM, the embedding model or `TOP_K`, edit that one file.

---

## Setup

Requires Python 3.10+.

```powershell
cd utility-ai-project
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                    # makes the `src` package importable from anywhere

copy .env.example .env              # macOS/Linux: cp .env.example .env
# then put your Groq key in .env (free at https://console.groq.com/keys)
```

The first run downloads the embedding model (~90 MB) from Hugging Face.

## Running

📘 **For a step-by-step walkthrough with expected output, checks and troubleshooting, see [docs/RUN_FLOW.md](docs/RUN_FLOW.md).**

Run commands with the virtual environment active. Because of `pip install -e .`, you can run a file either way: `python -m src.rag.generate_answer` or `python src\rag\generate_answer.py`.

**Build the knowledge base** (once, or after changing the PDF or the chunking):

```powershell
python -m src.ingestion.generate_bill    # 1. create PDF + JSON/CSV   (optional: already in data/)
python -m src.ingestion.extract_bill     # 2. PDF → extracted_pages.json
python -m src.ingestion.chunk_bill       # 3. → account_chunks.json (108 chunks)
python -m src.indexing.embed_chunks      # 4. → chroma_db/
```

**Ask questions:**

```powershell
python app.py
```

**Debugging tools:**

```powershell
python -m src.rag.retrieve_chunks        # show retrieved chunks + metadata (no LLM)
python -m src.rag.generate_answer        # test the LLM with a hardcoded context
python -m scripts.inspect_pdf            # per-page text check
python -m scripts.test_groq              # API key / model check
```

## Example questions

| Question | Route | Expected answer (from ground truth) |
|---|---|---|
| What is the total amount for CHILD-007? | account filter | ₹23,458.26 |
| What is the total consumption of Pune Plant? | location filter | 27,413 kWh across 10 accounts |
| What is the peak tariff rate? | semantic | ₹10 per kWh |
| How is tax calculated? | semantic | 5% of subtotal |

You can check any answer against `data/processed/utility_bills.json`. The whole bill covers 273,174 kWh and totals ₹27,90,174.24.

---

## Known limitations and next steps

- **Questions across all accounts don't work well.** "Which account has the highest bill?" uses semantic search, which returns only 5 chunks, so the LLM never sees most accounts. To fix this, send such questions to the structured JSON/CSV, a "text-to-pandas" tool, instead of to RAG.
- **The LLM does location totals.** `app.py` gives the LLM all 10 account chunks and lets it add them up. `retrieve_chunks.py` already computes the exact sum, so passing that number into the prompt would make totals reliable.
- **The routing uses regex and a fixed location list.** "the Pune site" or "child 7" won't be routed to a filter. An LLM-based query parser would handle these variations.
- **There's no evaluation set yet.** Since ground truth exists, a small script could ask 50 generated questions and score the answers automatically.
- **It only runs in the terminal.** A Streamlit or FastAPI front end could reuse `retrieve_chunks` and `generate_answer` unchanged.

## Tech stack

| Purpose | Tool |
|---|---|
| PDF generation | ReportLab, pandas |
| PDF text extraction | PyMuPDF |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (local) |
| Vector database | ChromaDB (persistent, on disk) |
| LLM | Groq API – `openai/gpt-oss-120b` |
