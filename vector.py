# vector.py

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# Load CSV design notes
df = pd.read_csv("engineering_design_notes.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# Vector DB settings
db_location = "./engineerbot_vector_db"
collection_name = "engineering_design_notes"
add_documents = not os.path.exists(db_location)

# Initialize Chroma vectorstore
vector_store = Chroma(
    collection_name=collection_name,
    persist_directory=db_location,
    embedding_function=embeddings,
)

if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content=row["Notes"],
            metadata={"category": row["Category"], "date": row["Date"]}
        )
        ids.append(str(i))
        documents.append(document)

    vector_store.add_documents(documents=documents, ids=ids)
    # Persistence is automatic in newer versions of langchain-chroma
    print(f"Vector database created with {len(documents)} documents at {db_location}.")
else:
    print(f"Existing vector database loaded from {db_location}.")

# Setup retriever
retrieve = vector_store.as_retriever(
    search_kwargs={"k": 5}
)
