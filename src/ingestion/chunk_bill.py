
import re
import json
from typing import List, Dict, Any

from src.config import EXTRACTED_PAGES_PATH as INPUT_PATH, CHUNKS_PATH as OUTPUT_PATH


ACCOUNT_PATTERN = re.compile(
    r"(?im)^Account:\s*(CHILD-\d+)\s*-\s*(.*?)\s*$"
)

# First line of a page -> section it starts.
# A page that starts with one of these is NOT a continuation of an account.
SECTION_HEADINGS = {
    "ENTERPRISE UTILITY SUMMARY BILL": "cover",
    "CONSOLIDATED BILLING SUMMARY": "billing_summary",
    "TARIFF AND BILLING RULES": "tariff_rules",
    "CHARGE DEFINITIONS": "charge_definitions",
    "RECONCILIATION AND VALIDATION NOTES": "reconciliation_notes",
}


def clean_page_header(text: str) -> str:
    """Remove repeated section headers from extracted PDF pages."""
    lines = text.splitlines()

    cleaned = [
        line for line in lines
        if not re.match(
            r"^\s*CHILD ACCOUNT DETAILS\s*-\s*PAGE\s*\d+\s*$",
            line,
            re.IGNORECASE
        )
    ]

    return "\n".join(cleaned).strip()


def page_section(text: str):
    """Return the section a page starts, or None if it has no known heading."""
    first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
    return SECTION_HEADINGS.get(first_line.upper())


def chunk_accounts(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:

    chunks = []

    current_account = None
    current_location = None
    current_text = []
    current_pages = []

    # Section of the most recent non-account page (e.g. the summary table
    # continues over pages 2-5 under the "Account ID" column header).
    current_section = None

    def add_page_content(text, page_number):
        """Append content and track its source page."""
        text = clean_page_header(text)

        if text:
            current_text.append(text)

            if page_number not in current_pages:
                current_pages.append(page_number)

    def finalize_account():
        """Save the currently buffered account."""

        nonlocal current_account
        nonlocal current_location
        nonlocal current_text
        nonlocal current_pages

        if current_account is None:
            return

        chunks.append({
            "chunk_id": f"chunk_{current_account}",
            "account_id": current_account,
            "location": current_location,
            "text": "\n".join(current_text).strip(),
            "metadata": {
                "account_id": current_account,
                "location": current_location,
                "page_numbers": current_pages.copy(),
                "section": "child_account_details"
            }
        })

        print(
            f"Saved {current_account} "
            f"from pages {current_pages}"
        )

        current_account = None
        current_location = None
        current_text = []
        current_pages = []

    def add_section_chunk(text, page_number, section):
        """Save a non-account page (cover, summary, tariff, notes...)."""
        text = clean_page_header(text)

        if not text:
            return

        chunks.append({
            "chunk_id": f"chunk_{section}_page_{page_number}",
            "account_id": "",
            "location": "",
            "text": text,
            "metadata": {
                "account_id": "",
                "location": "",
                "page_numbers": [page_number],
                "section": section
            }
        })

        print(f"Saved {section} from page {page_number}")

    # Process pages in document order
    for page in sorted(pages, key=lambda p: p["page_number"]):

        page_number = page["page_number"]
        page_text = page["text"]

        matches = list(ACCOUNT_PATTERN.finditer(page_text))

        # No new account marker on this page
        if not matches:
            heading_section = page_section(page_text)

            if heading_section is not None:
                # A new document section starts: the open account ends here.
                finalize_account()
                current_section = heading_section
                add_section_chunk(page_text, page_number, current_section)

            elif current_account is not None:
                # No heading: the open account continues onto this page.
                add_page_content(page_text, page_number)

            else:
                # No heading and no open account: continuation of the
                # current section (e.g. summary table pages).
                add_section_chunk(
                    page_text, page_number, current_section or "general"
                )

            continue

        # Preserve content before the first new account marker.
        # This may belong to the account from the previous page.
        if current_account is not None:
            add_page_content(
                page_text[:matches[0].start()],
                page_number
            )

        # Process all account markers on this page.
        for index, match in enumerate(matches):

            # A new account marker closes the previous account.
            finalize_account()

            current_account = match.group(1)
            current_location = match.group(2).strip()

            # Determine where this account's text ends.
            if index + 1 < len(matches):
                end_position = matches[index + 1].start()
            else:
                end_position = len(page_text)

            # Start at match.start() so the "Account: CHILD-xxx - Location"
            # line stays in the chunk text (needed for embedding/search).
            account_content = page_text[
                match.start():end_position
            ]

            add_page_content(
                account_content,
                page_number
            )

    # Important: Save the last account after processing all pages.
    finalize_account()

    return chunks


def main():

    # Input: previously extracted PDF page data.
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        pages = json.load(file)

    chunks = chunk_accounts(pages)

    # Save output as JSON.
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    account_chunks = [c for c in chunks if c["account_id"]]
    section_chunks = [c for c in chunks if not c["account_id"]]

    print("\n========== CHUNKING SUMMARY ==========")
    print(f"Total pages processed: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Account chunks: {len(account_chunks)}")
    print(f"Section chunks: {len(section_chunks)}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nFirst 5 accounts:")

    for chunk in account_chunks[:5]:
        print(
            chunk["account_id"],
            chunk["metadata"]["page_numbers"]
        )

    print("\nSection chunks:")

    for chunk in section_chunks:
        print(
            chunk["metadata"]["section"],
            chunk["metadata"]["page_numbers"]
        )


if __name__ == "__main__":
    main()
