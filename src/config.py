"""
Central configuration for the Utility Bill RAG project.

Every path is built from the project root, so scripts work no matter
which folder you run them from.
"""
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Step 1 output: synthetic bill + structured ground truth
PDF_PATH = RAW_DIR / "utility_summary_bill.pdf"
BILLS_JSON_PATH = PROCESSED_DIR / "utility_bills.json"
BILLS_CSV_PATH = PROCESSED_DIR / "utility_bills.csv"

# Step 2 output: raw text per PDF page
EXTRACTED_PAGES_PATH = PROCESSED_DIR / "extracted_pages.json"

# Step 3 output: account / section chunks
CHUNKS_PATH = PROCESSED_DIR / "account_chunks.json"

# Step 4 output: persistent vector database
CHROMA_DB_PATH = str(PROJECT_ROOT / "chroma_db")

# --------------------------------------------------
# Models and retrieval settings
# --------------------------------------------------

COLLECTION_NAME = "utility_bill_accounts"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 64

LLM_MODEL = "openai/gpt-oss-120b"
TOP_K = 5

# --------------------------------------------------
# Synthetic dataset settings
# --------------------------------------------------

PARENT_ID = "PARENT-1001"
BILLING_PERIOD = "November 2026"

LOCATIONS = [
    "Pune Plant",
    "Mumbai Office",
    "Nashik Unit",
    "Kolhapur Unit",
    "Nagpur Warehouse",
    "Aurangabad Facility",
    "Satara Branch",
    "Thane Office",
    "Solapur Unit",
    "Sangli Facility",
]
