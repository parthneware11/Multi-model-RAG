def rerank(results, query):
    """
    Simple rule-based reranking.
    """
    for r in results:
        score = 0
        if query.lower() in r["description"].lower():
            score += 1
        if "under" in query.lower():
            if r["price"] < 500:
                score += 1
        r["score"] = score

    return sorted(results, key=lambda x: x["score"], reverse=True)