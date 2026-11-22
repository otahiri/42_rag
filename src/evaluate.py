from src import (
    CliError,
    MinimalSource,
)


def evaluate_search_result(
    student_res: list[MinimalSource], ground_truth: list[MinimalSource]
) -> bool:
    return any(_evaluate_truth(student_res, truth) for truth in ground_truth)


def _calculate_IoU(source: MinimalSource, ground_truth: MinimalSource) -> bool:
    """Determine whether two source chunks overlap sufficiently.

    Args:
        source: The retrieved chunk.
        ground_truth: The ground truth chunk.

    Returns:
        ``True`` when the intersection-over-union exceeds 0.05.
    """
    if source.file_path != ground_truth.file_path:
        return False
    first_overlap_idx = max(
        source.first_character_index, ground_truth.first_character_index
    )
    last_overlap_idx = min(
        source.last_character_index, ground_truth.last_character_index
    )

    intersection = last_overlap_idx - first_overlap_idx
    if intersection <= 0:
        return False
    first_idx = min(
        source.first_character_index, ground_truth.first_character_index
    )
    last_idx = max(
        source.last_character_index, ground_truth.last_character_index
    )
    doc_union = last_idx - first_idx
    if doc_union <= 0:
        raise CliError("invalid first and last index")

    return (intersection / doc_union) > 0.05


def _evaluate_truth(
    sources: list[MinimalSource], ground_truth: MinimalSource
) -> bool:
    """Determine whether any source matches the ground-truth chunk."""
    return any(_calculate_IoU(source, ground_truth) for source in sources)
