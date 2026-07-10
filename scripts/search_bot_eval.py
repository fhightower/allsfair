"""Eval harness for the allsfair-worker search bot.

The TypeScript bot in allsfair-worker/src/bot.ts is a port of plan_trio_search
below. After changing weights or search parameters, re-measure here first:

    uv run python scripts/search_bot_eval.py --games 100
    uv run python scripts/search_bot_eval.py --games 50 --opponent hybrid

Measured 2026-07-10 (MIN_WEIGHT=0.25 N_CANDIDATES=16 K_OPPONENT=6):
  vs heuristic: 76% W / 14% L / 10% D (100 games)
  vs hybrid Q-bot: 94% W / 2% L+D (50 games)
"""

import argparse
import random
from copy import deepcopy

from allsfair.models import Board, Move, MovePair

from ml.action_space import legal_actions
from ml.constants import DIST_TO_HOME
from ml.opponents import heuristic_action
from ml.planning import apply_planned_action, clone_board_for_planning

MOVES_PER_ROUND = 3
PASS = {1: "a0b", 2: "i0h"}

import os

MIN_WEIGHT = float(os.environ.get("MIN_WEIGHT", "0.25"))
W_MATERIAL = float(os.environ.get("W_MATERIAL", "3.0"))
W_SQUARES = float(os.environ.get("W_SQUARES", "2.0"))
W_PROGRESS = float(os.environ.get("W_PROGRESS", "0.6"))
W_EXPOSED = float(os.environ.get("W_EXPOSED", "1.5"))
W_CAPTURE = float(os.environ.get("W_CAPTURE", "6.0"))
N_CANDIDATES = int(os.environ.get("N_CANDIDATES", "16"))
K_OPPONENT = int(os.environ.get("K_OPPONENT", "6"))


# ---------------------------------------------------------------- evaluation

def evaluate(board: Board, me: int) -> float:
    them = 2 if me == 1 else 1
    winner = board.winner
    if winner == me:
        return 1_000_000.0
    if winner == them:
        return -1_000_000.0

    my_home = "a" if me == 1 else "i"
    their_home = "a" if them == 1 else "i"

    material = 0.0
    squares = 0.0
    progress = 0.0
    home_threat = 0.0

    for name, node in board.state.items():
        if node.owner == me and node.troop_count > 0:
            material += node.troop_count
            squares += 1
            # closer to enemy home = more valuable
            progress += node.troop_count * (4 - DIST_TO_HOME[me][name])
        elif node.owner == them and node.troop_count > 0:
            material -= node.troop_count
            squares -= 1
            progress -= node.troop_count * (4 - DIST_TO_HOME[them][name])
            # enemy troops near my home are a threat, weighted by proximity
            dist_to_my_home = DIST_TO_HOME[them][name]
            if dist_to_my_home <= 2:
                home_threat += node.troop_count * (3 - dist_to_my_home)

    my_home_node = board.state[my_home]
    home_garrison = my_home_node.troop_count if my_home_node.owner == me else 0
    if my_home_node.owner == them:
        home_threat += 50.0
    # threat matters only when undefended
    exposed = max(0.0, home_threat * 2.0 - home_garrison)

    their_home_node = board.state[their_home]
    capture_progress = W_CAPTURE if their_home_node.owner == me else 0.0

    return (
        material * W_MATERIAL
        + squares * W_SQUARES
        + progress * W_PROGRESS
        - exposed * W_EXPOSED
        + capture_progress
    )


# ---------------------------------------------------------------- search bot

def _candidate_moves(board: Board, player: int) -> list[str]:
    return [str(a.to_move(player)) for a in legal_actions(board, player)]


def _opponent_replies(board: Board, opponent: int, rng: random.Random, k: int) -> list[str]:
    """Top-k distinct heuristic replies plus one greedy rush toward my home."""
    replies: list[str] = []
    for _ in range(k * 3):
        action = heuristic_action(board, opponent, rng)
        if action.is_pass:
            break
        s = str(action.to_move(opponent))
        if s not in replies:
            replies.append(s)
        if len(replies) >= k:
            break
    if not replies:
        replies.append(PASS[opponent])
    return replies


def _heuristic_scored_actions(board: Board, player: int):
    """Replicates the heuristic's scoring, returning (score, action) sorted desc."""
    from ml.constants import DIST_TO_HOME as D

    opponent = 2 if player == 1 else 1
    scored = []
    for action in legal_actions(board, player):
        real_move = action.to_move(player)
        destination = board.state[real_move.end]
        score = (D[player][real_move.start] - D[player][real_move.end]) * 1.2
        score += action.troops * 0.08
        if destination.owner == opponent:
            score += min(action.troops, destination.troop_count) * 0.6
            if action.troops >= destination.troop_count:
                score += 1.0
        elif destination.owner == 0:
            score += 0.45
        if real_move.end == ("i" if player == 1 else "a"):
            score += 1.5
        scored.append((score, action))
    scored.sort(key=lambda pair: (-pair[0], pair[1].key))
    return scored


def sample_trio(board: Board, player: int, rng: random.Random, top_n: int = 1) -> list[str]:
    """Heuristic trio; with top_n > 1, each slot samples among the top-n actions."""
    plan = clone_board_for_planning(board)
    moves = []
    for _ in range(MOVES_PER_ROUND):
        scored = _heuristic_scored_actions(plan, player)
        if not scored:
            moves.append(PASS[player])
            continue
        pool = scored[: min(top_n, len(scored))]
        action = rng.choice(pool)[1]
        apply_planned_action(plan, player, action)
        moves.append(str(action.to_move(player)))
    return moves


def _simulate_round(board: Board, my_trio: list[str], opp_trio: list[str], me: int) -> float:
    sim = deepcopy(board)
    for mine, theirs in zip(my_trio, opp_trio):
        p1, p2 = (mine, theirs) if me == 1 else (theirs, mine)
        sim.apply_move_pair(MovePair(Move(p1), Move(p2)))
        if sim.winner:
            break
    sim.restock()
    return evaluate(sim, me)


def plan_trio_search(board: Board, me: int, rng: random.Random) -> list[str]:
    them = 2 if me == 1 else 1

    # Candidate trios: pure heuristic + diversified samples
    candidates = [sample_trio(board, me, rng, top_n=1)]
    for _ in range(N_CANDIDATES - 1):
        candidates.append(sample_trio(board, me, rng, top_n=3))
    # dedupe, keep order
    seen: set[tuple] = set()
    unique = []
    for trio in candidates:
        key = tuple(trio)
        if key not in seen:
            seen.add(key)
            unique.append(trio)

    # Opponent model: their heuristic trio + samples
    opp_trios = [sample_trio(board, them, rng, top_n=1)]
    for _ in range(K_OPPONENT - 1):
        opp_trios.append(sample_trio(board, them, rng, top_n=3))

    best_score, best = None, unique[0]
    for trio in unique:
        outcomes = [_simulate_round(board, trio, opp, me) for opp in opp_trios]
        score = MIN_WEIGHT * min(outcomes) + (1 - MIN_WEIGHT) * (
            sum(outcomes) / len(outcomes)
        )
        if best_score is None or score > best_score:
            best_score, best = score, trio
    return best


# ------------------------------------------------------------ opponent trios

def plan_trio_heuristic(board: Board, player: int, rng: random.Random) -> list[str]:
    plan = clone_board_for_planning(board)
    moves = []
    for _ in range(MOVES_PER_ROUND):
        actions = legal_actions(plan, player)
        if not actions:
            moves.append(PASS[player])
            continue
        action = heuristic_action(plan, player, rng)
        if action.is_pass:
            moves.append(PASS[player])
            continue
        apply_planned_action(plan, player, action)
        moves.append(str(action.to_move(player)))
    return moves


def make_hybrid_planner(checkpoint: str):
    from ml.backend_bot import plan_ml_move_trio

    def plan(board: Board, player: int, rng: random.Random) -> list[str]:
        assert player == 2, "hybrid bot only plays player 2"
        guid = f"proto-{rng.random()}"
        return [str(m) for m in plan_ml_move_trio(board, checkpoint, guid, 0)]

    return plan


# ------------------------------------------------------------------ game loop

def play_game(p1_planner, p2_planner, seed: int, max_rounds: int = 40) -> int:
    rng1 = random.Random(seed * 2 + 1)
    rng2 = random.Random(seed * 2 + 2)
    board = Board()
    for _ in range(max_rounds):
        t1 = p1_planner(board, 1, rng1)
        t2 = p2_planner(board, 2, rng2)
        for m1, m2 in zip(t1, t2):
            board.apply_move_pair(MovePair(Move(m1), Move(m2)))
        board.restock()
        if board.winner:
            return board.winner
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--opponent", choices=["heuristic", "hybrid"], default="heuristic")
    parser.add_argument("--checkpoint", default="checkpoints/tabular_q_v1.json")
    parser.add_argument("--search-as", choices=["1", "2"], default="2")
    args = parser.parse_args()

    if args.opponent == "hybrid":
        opp = make_hybrid_planner(args.checkpoint)
        search_as = 1  # hybrid only plays P2
    else:
        opp = plan_trio_heuristic
        search_as = int(args.search_as)

    wins = losses = draws = 0
    for seed in range(args.games):
        if search_as == 2:
            result = play_game(opp, plan_trio_search, seed)
            me = 2
        else:
            result = play_game(plan_trio_search, opp, seed)
            me = 1
        if result == me:
            wins += 1
        elif result == 0:
            draws += 1
        else:
            losses += 1

    total = args.games
    print(f"search bot (P{search_as}) vs {args.opponent}: "
          f"W {wins} ({100*wins/total:.0f}%)  L {losses}  D {draws}")


if __name__ == "__main__":
    main()
