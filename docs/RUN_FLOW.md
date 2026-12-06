# Run Flow: from PDF creation to a RAG answer

This guide runs the whole project in order, from creating the bill PDF to asking questions. For each step it gives the command, what the step does, the files it reads and writes, the output you should see and how to check it worked.

For *why* the project is designed this way, see the [README](../README.md).

---

## Overview

```
  STEP 0   Setup (once)               venv + packages + .env
     │
  STEP 1   generate_bill     ──▶  data/raw/utility_summary_bill.pdf
     │                            data/processed/utility_bills.json / .csv
     │
  STEP 2   inspect_pdf       ──▶  (check only: is the text extractable?)
     │
  STEP 3   extract_bill      ──▶  data/processed/extracted_pages.json
     │
  STEP 4   chunk_bill        ──▶  data/processed/account_chunks.json
     │
  STEP 5   embed_chunks      ──▶  chroma_db/
     │
  STEP 6   test_groq         ──▶  (check only: does the LLM key work?)
     │
  STEP 7   retrieve_chunks   ──▶  (check only: does search find the right chunks?)
     │
  STEP 8   app.py            ──▶  final answers
```

Each step reads the file the step before it wrote, so **run them in order**. Steps 2, 6 and 7 are checks: they don't create anything the next step needs, but they show early if something is wrong.

> **Important:** run every command with the virtual environment active (`(.venv)` in your prompt). After `pip install -e .` from Step 0, `python -m src.ingestion.chunk_bill` and `python src\ingestion\chunk_bill.py` both work.

---

## Step 0: Setup (once)

```powershell
cd D:\AIML_Campusx\RAG\utility-ai-project
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .                    # makes the `src` package importable from anywhere
copy .env.example .env
```

Open `.env` and set your key:

```
GROQ_API_KEY=gsk_...
```

**Check:** your prompt starts with `(.venv)`.

---

## Step 1: Create the bill PDF

```powershell
python -m src.ingestion.generate_bill
```

| | |
|---|---|
| **Script** | `src/ingestion/generate_bill.py` |
| **Reads** | nothing |
| **Writes** | `data/raw/utility_summary_bill.pdf`, `data/processed/utility_bills.json`, `data/processed/utility_bills.csv` |
| **What it does** | Creates 100 synthetic child accounts under parent `PARENT-1001` at 10 locations. It calculates peak/off-peak, fuel, fixed, regulatory and tax charges for each, writes a 58-page PDF and saves the same numbers as JSON/CSV. |

**Expected output (ends with):**
```
PROJECT GENERATION COMPLETED
Child Accounts: 100
Consolidated Amount: Rs. 2,790,174.24
PDF: ...\data\raw\utility_summary_bill.pdf
JSON: ...\data\processed\utility_bills.json
CSV: ...\data\processed\utility_bills.csv
```

**Check:** open the PDF and confirm it has 58 pages.

> The random seed is fixed (`random.seed(42)`), so every run produces the same numbers. You can skip this step if the PDF already exists in `data/raw/`. `utility_bills.json` is the **ground truth** you use later to check the RAG answers.

---

## Step 2: Inspect the PDF (check)

```powershell
python -m scripts.inspect_pdf
```

| | |
|---|---|
| **Script** | `scripts/inspect_pdf.py` |
| **Reads** | `data/raw/utility_summary_bill.pdf` |
| **Writes** | nothing |
| **What it does** | Counts the text and images on each page to decide whether plain text extraction is enough or OCR is needed. |

**Expected output:**
```
Total pages: 58

Page: 1
Extracted characters: 182
Embedded images: 0
Status: Digital text available
...
```

**Check:** every page says `Digital text available`. If a page says `OCR may be required`, Step 3 will get no text from it.

---

## Step 3: Extract text from the PDF

```powershell
python -m src.ingestion.extract_bill
```

| | |
|---|---|
| **Script** | `src/ingestion/extract_bill.py` |
| **Reads** | `data/raw/utility_summary_bill.pdf` |
| **Writes** | `data/processed/extracted_pages.json` |
| **What it does** | Uses PyMuPDF to save each page's text with its page number. |

**Expected output (ends with):**
```
Page 58: 531 characters extracted

Extraction completed!
Total pages: 58
Total characters: 40683
Output: ...\data\processed\extracted_pages.json
```

**Check:** `extracted_pages.json` is a list of 58 objects, each with `page_number`, `text`, `character_count`, `source` and `extraction_method`.

---

## Step 4: Chunk the text

```powershell
python -m src.ingestion.chunk_bill
```

| | |
|---|---|
| **Script** | `src/ingestion/chunk_bill.py` |
| **Reads** | `data/processed/extracted_pages.json` |
| **Writes** | `data/processed/account_chunks.json` |
| **What it does** | Removes repeated page headers. Groups the pages for each `Account: CHILD-xxx` into **one chunk per account** and makes **one chunk per page** for the cover, billing summary, tariff rules, charge definitions and reconciliation notes. Attaches metadata (`account_id`, `location`, `section`, `page_numbers`) to every chunk. |

**Expected output:**
```
========== CHUNKING SUMMARY ==========
Total pages processed: 58
Total chunks: 108
Account chunks: 100
Section chunks: 8
Output: ...\data\processed\account_chunks.json

First 5 accounts:
CHILD-001 [6]
CHILD-002 [6]
...
```

**Check:** exactly **100 account chunks**. Fewer means some account headings weren't detected, and those accounts can't be found in Step 7.

---

## Step 5: Create embeddings and store them in ChromaDB

```powershell
python -m src.indexing.embed_chunks
```

| | |
|---|---|
| **Script** | `src/indexing/embed_chunks.py` |
| **Reads** | `data/processed/account_chunks.json` |
| **Writes** | `chroma_db/` (collection `utility_bill_accounts`) |
| **What it does** | Turns each chunk's text into a 384-number vector with `all-MiniLM-L6-v2`, then upserts the ID, text, vector and metadata into a persistent ChromaDB collection, 64 chunks per batch. |

**Expected output:**
```
Loading embedding model...
Embedding model loaded successfully!
Total chunks loaded: 108
ChromaDB initialized successfully!
Chunks to embed: 108
Processed 64/108 chunks
Processed 108/108 chunks

Embedding generation completed!

========== VECTOR DB SUMMARY ==========
Collection: utility_bill_accounts
Total stored embeddings: 108
Embedding model: all-MiniLM-L6-v2
```

**Check:** `Total stored embeddings: 108`.

> The first run downloads the model (~90 MB), so it takes longer. Re-running is safe: `upsert` overwrites chunks with the same ID instead of adding duplicates.

---

## Step 6: Test the LLM connection (check)

```powershell
python -m scripts.test_groq
```

| | |
|---|---|
| **Script** | `scripts/test_groq.py` |
| **Reads** | `.env` (`GROQ_API_KEY`) |
| **Writes** | nothing |
| **What it does** | Sends one test prompt to Groq (`openai/gpt-oss-120b`) and prints the reply and token usage. |

**Expected output:**
```
========== GROQ RESPONSE ==========
**RAG = Retrieval-Augmented Generation** ...

========== TOKEN USAGE ==========
Prompt tokens: 93
Completion tokens: 300
Total tokens: 393
```

**Check:** you get a reply rather than an error. The reply is cut off at 300 tokens on purpose; this step only checks the connection.

---

## Step 7: Test retrieval without the LLM (check)

```powershell
python -m src.rag.retrieve_chunks
```

| | |
|---|---|
| **Script** | `src/rag/retrieve_chunks.py` |
| **Reads** | `chroma_db/` |
| **Writes** | nothing |
| **What it does** | Asks for a question and shows which chunks would be sent to the LLM, with their metadata. For location questions it also adds up the kWh in Python. |

Try one question for each retrieval route:

| Type this | Route printed | You should see |
|---|---|---|
| `Total amount for CHILD-007` | `Using account metadata filter: CHILD-007` | 1 chunk, the CHILD-007 account |
| `Total consumption of Pune Plant` | `Using location metadata filter: Pune Plant` | 10 chunks, then `Total consumption: 27,413 kWh` |
| `What is the peak tariff rate` | `Using semantic similarity search` | 5 chunks, with the tariff rules among them |

**Check:** each question takes the route shown in the table and returns the right chunks.

---

## Step 8: Run the RAG app

```powershell
python app.py
```

| | |
|---|---|
| **Script** | `app.py`, which uses `src/rag/retrieve_chunks.py` and `src/rag/generate_answer.py` |
| **Reads** | `chroma_db/`, `.env` |
| **What it does** | Asks for a question, retrieves the relevant chunks (Step 7), joins them into a context and asks the LLM to answer from that context only. |

**Example session:**
```
Ask your utility billing question: What is the total amount for CHILD-007?

Using account metadata filter: CHILD-007

========== FINAL RAG ANSWER ==========
The total amount for account CHILD-007 is Rs. 23,458.26.
```

**Check answers against the ground truth** (`data/processed/utility_bills.json`):

| Question | Correct answer |
|---|---|
| What is the total amount for CHILD-007? | ₹23,458.26 |
| What is the total consumption of Pune Plant? | 27,413 kWh |
| What is the peak tariff rate? | ₹10 per kWh |
| How is tax calculated? | 5% of the subtotal |

The app answers one question per run. Run `python app.py` again for the next question.

---

## Copy-paste: run everything

```powershell
cd D:\AIML_Campusx\RAG\utility-ai-project
.venv\Scripts\Activate.ps1

python -m src.ingestion.generate_bill     # 1. PDF + ground truth
python -m scripts.inspect_pdf             # 2. check
python -m src.ingestion.extract_bill      # 3. PDF → pages
python -m src.ingestion.chunk_bill        # 4. pages → chunks
python -m src.indexing.embed_chunks       # 5. chunks → ChromaDB
python -m scripts.test_groq               # 6. check
python app.py                             # 8. ask questions
```

---

## When to re-run what

| You changed… | Re-run from |
|---|---|
| Account data or PDF layout (`generate_bill.py`) | Step 1 |
| The PDF file itself | Step 3 |
| Chunking logic (`chunk_bill.py`) | Step 4. Also delete `chroma_db/` first so old chunk IDs don't stay behind. |
| Embedding model (`EMBEDDING_MODEL` in `src/config.py`) | Step 5. Delete `chroma_db/` first, because vectors from different models can't be mixed. |
| Retrieval logic, prompt or LLM model | Nothing. Just run `python app.py`. |

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Project not installed in the venv, or venv not active | Activate `.venv`, then run `pip install -e .` once from `utility-ai-project` |
| `ModuleNotFoundError: No module named 'pymupdf'` (or `groq`, `chromadb`, …) | venv not active, or packages not installed | `.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt` |
| `FileNotFoundError: ... extracted_pages.json` / `account_chunks.json` | Skipped an earlier step | Run the steps in order |
| `chromadb.errors.NotFoundError: Collection [utility_bill_accounts] does not exist` | Step 5 not run yet | `python -m src.indexing.embed_chunks` |
| `groq.AuthenticationError` (401) | Missing or wrong `GROQ_API_KEY` | Check `.env` in the project root |
| `groq.NotFoundError ... model_not_found` (404) | Groq retired the model | Change `LLM_MODEL` in `src/config.py` to a model your key lists |
| `UnicodeEncodeError: 'charmap' codec` | Windows console can't print a character in the answer | `$env:PYTHONIOENCODING="utf-8"` before running |
| Answer says "information is not available" | Retrieval missed the right chunk | Run Step 7 with the same question to see what was retrieved |
