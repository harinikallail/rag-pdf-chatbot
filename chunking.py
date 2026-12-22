
from pypdf import PdfReader

# Step 1: Read the PDF
reader = PdfReader("RAG.pdf")

# Step 2: Combine text from all pages
full_text = ""

for page in reader.pages:
    full_text += (page.extract_text() or "") + "\n"

# Step 3: Set chunk size and overlap
chunk_size = 500
chunk_overlap = 100

# Step 4: Create chunks
chunks = []

for start in range(0, len(full_text), chunk_size - chunk_overlap):
    end = start + chunk_size
    chunk = full_text[start:end]
    chunks.append(chunk)

    if end >= len(full_text):
        break

# Step 5: Display results
print("Total characters:", len(full_text))
print("Total chunks:", len(chunks))

print("\nFirst chunk:")
print(chunks[0])

print("\nSecond chunk:")
print(chunks[1])
