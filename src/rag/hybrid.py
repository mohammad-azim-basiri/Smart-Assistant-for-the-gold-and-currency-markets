def rrf_fuse(rankings: list[list[str]],k: int = 60,top_k: int = 20) -> list[str]:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    scores: dict[str, float] = {}

    for ranking in rankings:
        # Remove duplicate chunk IDs while preserving their order
        unique_ranking = list(dict.fromkeys(ranking))

        for rank, chunk_id in enumerate(unique_ranking, start=1):
            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + 1.0 / (k + rank)
            )

    return sorted(
        scores,
        key=lambda chunk_id: (-scores[chunk_id], chunk_id)
    )[:top_k]