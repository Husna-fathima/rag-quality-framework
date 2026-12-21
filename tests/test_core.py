from app.core import load_docs, MemoryRetriever,QdrantRetriever
docs = load_docs()

# retriever = MemoryRetriever(docs)
retriever = QdrantRetriever(docs)

# results = retriever.search(
#     "What is the annual vacation leave entitlement?",
#     k=3
# )
results = retriever.search(
    "Password policy"
)
print(results)
# for result in results:
#     print(result)
