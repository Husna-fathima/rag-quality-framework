from app.core import Pipeline, QdrantRetriever, load_docs


def fake_generator(question, contexts):

    return {
        "answer": "Employees receive 100 days of leave.",
        # "citations": ["fake-document-id"],
         "citations": [contexts[0]
         ["id"] ],
        "abstained": False
    }


retriever = QdrantRetriever(load_docs())

pipeline = Pipeline(
    retriever=retriever,
    generator=fake_generator
)

try:
    result = pipeline.invoke(
        "What is the annual vacation leave entitlement?"
    )

    print(result["answer"])
    print(result["citations"])
    print(result["abstained"])

finally:
    retriever.close()