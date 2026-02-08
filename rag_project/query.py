from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

# Load embeddings (same as ingestion)
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector database
db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding
)

# Load free local LLM (text generation)
qa_model = pipeline(
    "text-generation",
    model="google/flan-t5-small"
)

# Ask question
query = input("Ask a question: ")

# Retrieve relevant docs
docs = db.similarity_search(query, k=2)
context = "\n".join([doc.page_content for doc in docs])

prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{query}

Answer:
"""

result = qa_model(prompt, max_length=150, do_sample=False)
print("\n🤖 Answer:\n", result[0]["generated_text"])
