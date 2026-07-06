"""Generate parity fixtures for the TypeScript engine port.

Replays scripted and seeded-random games through the Python engine and
records the board after every move pair, so the TS port can assert
byte-identical behavior (including final HTML).

Usage:
    uv run python scripts/generate_parity_fixtures.py ../allsfair-worker/test/fixtures/parity.json
"""

import json
import random
import sys
from pathlib import Path

from allsfair.models import (
    TEAM_1_DESIGNATION,
    TEAM_2_DESIGNATION,
    Board,
    Move,
    MovePair,
    starting_board,
)

SCRIPTED_SCENARIOS = {
    "opening_march": [("a2b", "i2h"), ("b2e", "h2e"), ("a1d", "i1f")],
    "clamp_and_zeroed_origin": [("a9b", "b1e"), ("b3c", "i9h"), ("c1f", "h9e")],
    "swap_unequal": [("a3b", "i3f"), ("b3e", "f1i"), ("e3f", "f2e")],
}


def serialize_state(state) -> dict:
    return {name: [node.owner, node.troop_count] for name, node in state.items()}


def replay(pairs):
    """Replay move-pair strings exactly like db.py: restock after every 3rd pair."""
    board = Board()
    states = []
    for idx, (p1, p2) in enumerate(pairs, start=1):
        board.apply_move_pair(MovePair(Move(p1), Move(p2)))
        if idx % 3 == 0:
            board.restock()
        states.append(serialize_state(board.state))
    return board, states


def random_move(rng: random.Random, board: Board, team: int) -> str:
    owned = board.populated_squares_owned(team)
    if not owned:
        home = "a" if team == TEAM_1_DESIGNATION else "i"
        return f"{home}1{starting_board[home].neighbors[0]}"
    start = rng.choice(owned)
    end = rng.choice(starting_board[start].neighbors)
    # Over-request sometimes to exercise clamping
    count = rng.randint(1, board.state[start].troop_count + 2)
    return f"{start}{count}{end}"


def random_playout(seed: int, max_rounds: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    board = Board()
    pairs = []
    for _ in range(max_rounds):
        for _ in range(3):
            p1 = random_move(rng, board, TEAM_1_DESIGNATION)
            p2 = random_move(rng, board, TEAM_2_DESIGNATION)
            pairs.append((p1, p2))
            board.apply_move_pair(MovePair(Move(p1), Move(p2)))
        board.restock()
        if board.winner:
            break
    return pairs


def main(output_path: str) -> None:
    scenarios = dict(SCRIPTED_SCENARIOS)
    for seed in (1, 2, 3, 4, 5):
        scenarios[f"seeded_playout_{seed}"] = random_playout(seed, max_rounds=20)

    fixtures = []
    for name, pairs in scenarios.items():
        board, states = replay(pairs)
        fixtures.append(
            {
                "name": name,
                "pairs": [list(p) for p in pairs],
                "states": states,
                "winner": board.winner,
                "final_html": board.to_html_table(),
            }
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixtures, indent=2))
    print(f"Wrote {len(fixtures)} scenarios to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
