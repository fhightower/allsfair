#!/usr/bin/env python3
"""Lightweight local CLI demo for two-human Allsfair gameplay."""

import argparse
from getpass import getpass

from allsfair.exceptions import ImproperlyFormattedMove, InvalidMove
from allsfair.models import Board, Move, MovePair

MOVES_PER_ROUND = 3
TEAM_NAMES = {1: "Player 1", 2: "Player 2"}


def render_board(board: Board) -> str:
    rows = [("a", "b", "c"), ("d", "e", "f"), ("g", "h", "i")]
    lines: list[str] = []
    for row in rows:
        cells: list[str] = []
        for square in row:
            node = board.state[square]
            owner = f"P{node.owner}" if node.owner else "P0"
            cells.append(f"{square}:{owner}:{node.troop_count}")
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def _read_move(prompt: str, hidden: bool) -> str:
    if hidden:
        try:
            return getpass(prompt)
        except Exception:
            return input(prompt)
    return input(prompt)


def collect_move_trio(player: int, hidden_input: bool) -> list[Move]:
    moves: list[Move] = []

    print(f"\n{TEAM_NAMES[player]}: plan your {MOVES_PER_ROUND} moves")
    while len(moves) < MOVES_PER_ROUND:
        idx = len(moves) + 1
        raw_move = (
            _read_move(f"  Move {idx} (format a2b): ", hidden=hidden_input)
            .strip()
            .lower()
        )

        try:
            move = Move(raw_move)
        except (ImproperlyFormattedMove, InvalidMove) as exc:
            print(f"  Invalid format/routing: {exc}")
            continue

        moves.append(move)

    return moves


def resolve_round(board: Board, p1_moves: list[Move], p2_moves: list[Move]) -> bool:
    print("\nResolving move pairs...")
    for i, (p1, p2) in enumerate(zip(p1_moves, p2_moves), start=1):
        pair = MovePair(p1, p2)
        print(f"\nPair {i}: P1 {p1} vs P2 {p2}")
        board.apply_move_pair(pair)
        print(render_board(board))

        if winner := board.winner:
            print(f"\nWinner: {TEAM_NAMES[winner]}")
            return True

    board.restock()
    print("\nAfter restock:")
    print(render_board(board))

    if winner := board.winner:
        print(f"\nWinner: {TEAM_NAMES[winner]}")
        return True

    return False


def run_game(max_rounds: int, hide_moves: bool) -> None:
    board = Board()

    print("Allsfair Local Demo CLI")
    print("Enter moves as {from}{troops}{to}, e.g. a3b")
    print("\nInitial board:")
    print(render_board(board))

    for round_num in range(1, max_rounds + 1):
        print(f"\n{'=' * 8} Round {round_num} {'=' * 8}")

        p1_moves = collect_move_trio(player=1, hidden_input=hide_moves)
        if hide_moves:
            input("\nPass to Player 2, then press Enter...")

        p2_moves = collect_move_trio(player=2, hidden_input=hide_moves)

        if resolve_round(board, p1_moves, p2_moves):
            return

    print(f"\nReached max rounds ({max_rounds}) without a winner.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play a local 2-player Allsfair demo game"
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=100,
        help="Maximum number of rounds before stopping (default: 100)",
    )
    parser.add_argument(
        "--show-input",
        action="store_true",
        help="Show move text while typing (default hides input while typing)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_rounds < 1:
        raise ValueError("--max-rounds must be at least 1")
    run_game(max_rounds=args.max_rounds, hide_moves=not args.show_input)


if __name__ == "__main__":
    main()
