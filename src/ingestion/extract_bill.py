
import pymupdf
import json

from src.config import PDF_PATH, EXTRACTED_PAGES_PATH as OUTPUT_PATH


def extract_pdf_text(pdf_path):

    document = pymupdf.open(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text").strip()

        page_data = {
            "page_number": page_number,
            "text": text,
            "character_count": len(text),
            "source": pdf_path.name,
            "extraction_method": "digital_pdf"
        }

        extracted_pages.append(page_data)

        print(
            f"Page {page_number}: "
            f"{len(text)} characters extracted"
        )

    document.close()

    return extracted_pages


def main():

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    pages = extract_pdf_text(PDF_PATH)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(pages, file, indent=4, ensure_ascii=False)

    print("\nExtraction completed!")
    print("Total pages:", len(pages))
    print(
        "Total characters:",
        sum(p["character_count"] for p in pages)
    )
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
