import pymupdf

from src.config import PDF_PATH as pdf_path

doc = pymupdf.open(pdf_path)

print("Total pages:", len(doc))

for page_number, page in enumerate(doc, start=1):
    text = page.get_text("text").strip()
    images = page.get_images(full=True)

    print(f"\nPage: {page_number}")
    print("Extracted characters:", len(text))
    print("Embedded images:", len(images))

    if len(text) > 50:
        print("Status: Digital text available")
    else:
        print("Status: OCR may be required")

doc.close()
