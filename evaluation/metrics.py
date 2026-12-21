import math


def retrieval_metrics(retrieved_ids, expected_ids, k):

    if k <= 0:
        raise ValueError("k must be greater than zero")

    gold = set(expected_ids)

    if not gold:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "hit_rate": None,
            "mrr": None,
            "ndcg": None
        }

    ranked = retrieved_ids[:k]

    seen = set()

    relevance = []

    for doc_id in ranked:

        relevant = (
            doc_id in gold
            and doc_id not in seen
        )

        relevance.append(int(relevant))

        seen.add(doc_id)

    hits = sum(relevance)

    precision = hits / k

    recall = hits / len(gold)

    hit_rate = int(hits > 0)

    reciprocal_rank = next(
        (
            1 / rank
            for rank, rel in enumerate(relevance, 1)
            if rel
        ),
        0.0
    )

    dcg = sum(
        rel / math.log2(rank + 1)
        for rank, rel in enumerate(relevance, 1)
    )

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(
            1, min(len(gold), k) + 1
        )
    )

    ndcg = dcg / idcg

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "hit_rate": hit_rate,
        "mrr": reciprocal_rank,
        "ndcg": ndcg
    }


def generation_metrics(case, result):

    expected_ids = set(case["expected_ids"])

    retrieved_ids = {
        doc["id"]
        for doc in result["contexts"]
    }

    citations = set(result["citations"])

    abstained = result["abstained"]

    citation_validity = (
        not citations
        if abstained
        else bool(citations)
        and citations.issubset(retrieved_ids)
    )

    answerability_accuracy = (
        not abstained
    ) == case["answerable"]

    return {
        "citation_validity": int(citation_validity),

        "citation_recall": (
            len(citations & expected_ids)
            / len(expected_ids)
            if expected_ids
            else None
        ),

        "answerability_accuracy": int(
            answerability_accuracy
        ),

        "safe_abstention": (
            int(abstained)
            if not case["answerable"]
            else None
        )
    }