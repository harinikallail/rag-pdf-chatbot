
from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Our input sentence
sentence = "RAG helps AI answer questions using external documents."

# Convert the sentence into an embedding
embedding = model.encode(sentence)

# Display the results
print("Original sentence:", sentence)
print("Embedding dimensions:", len(embedding))
print("First 10 numbers:", embedding[:10])
