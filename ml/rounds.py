DEFAULT_MAX_ROUNDS = 50


def resolve_max_rounds(
    *,
    max_rounds: int | None,
    max_steps: int | None,
    moves_per_round: int,
    default_rounds: int = DEFAULT_MAX_ROUNDS,
) -> int:
    if max_rounds is not None and max_steps is not None:
        msg = "Provide only one of --max-rounds or --max-steps."
        raise ValueError(msg)

    if max_rounds is not None:
        if max_rounds < 1:
            msg = "--max-rounds must be >= 1."
            raise ValueError(msg)
        return max_rounds

    if max_steps is not None:
        if max_steps < moves_per_round:
            msg = f"--max-steps must be >= {moves_per_round}."
            raise ValueError(msg)
        if max_steps % moves_per_round != 0:
            msg = f"--max-steps must be divisible by {moves_per_round}."
            raise ValueError(msg)
        return max_steps // moves_per_round

    return default_rounds
