

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

# 1. Read the PDF
reader = PdfReader("RAG.pdf")

full_text = ""

for page in reader.pages:
    full_text += (page.extract_text() or "") + "\n"

# 2. Create chunks
chunk_size = 500
chunk_overlap = 100
chunks = []

for start in range(0, len(full_text),
                   chunk_size - chunk_overlap):

    end = start + chunk_size
    chunks.append(full_text[start:end])

    if end >= len(full_text):
        break

# 3. Generate embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(
    chunks,
    normalize_embeddings=True
)

print("Embedding matrix:", embeddings.shape)

# 4. Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print("Total stored vectors:", index.ntotal)

# 5. Ask a question
question = input("\nAsk a question: ")

# 6. Convert question into embedding
question_embedding = model.encode(
    [question],
    normalize_embeddings=True
)

# 7. Retrieve top 3 relevant chunks
scores, indices = index.search(
    question_embedding, 3
)

# 8. Display results
for i, idx in enumerate(indices[0]):
    print(f"\nResult {i + 1}")
    print(f"Similarity: {scores[0][i]:.4f}")
    print(chunks[idx])
