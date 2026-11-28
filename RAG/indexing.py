from file_reader import extract_paragraph
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store=InMemoryVectorStore(embeddings)

chucks=extract_paragraph("..\\pdfs\\Penguins_ACL.pdf")
vector_store.add_texts(texts=chucks)

print(f"indexed {len(chucks)}  chunks")
