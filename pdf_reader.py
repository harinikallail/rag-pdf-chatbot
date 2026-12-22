
from pypdf import PdfReader

reader = PdfReader("RAG.pdf")

print("Total pages:", len(reader.pages))

for page in reader.pages:
    text = page.extract_text()
    print(text)

