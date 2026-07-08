import hashlib
import random
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from ml.action_space import Action, legal_actions
from ml.inference_artifact import JsonInferencePolicy, is_json_inference_artifact
from ml.opponents import heuristic_action
from ml.planning import apply_planned_action, clone_board_for_planning
from ml.policy import TabularQPolicy
from ml.state import state_key
from allsfair.models import Move

BOT_PLAYER = 2
MOVES_PER_ROUND = 3
PASS_MOVE = Move("i0h")


class _PolicyLike(Protocol):
    def has_state(self, state_key: str) -> bool: ...
    def best_action(self, state_key: str, legal_action_keys: list[str], rng: random.Random) -> str: ...


@lru_cache(maxsize=1)
def _load_policy(checkpoint_path: str) -> _PolicyLike | None:
    if not Path(checkpoint_path).exists():
        return None
    if is_json_inference_artifact(checkpoint_path):
        return JsonInferencePolicy(checkpoint_path)
    return TabularQPolicy.load(checkpoint_path)


def seed_for_game_round(game_guid: str, completed_rounds: int) -> int:
    digest = hashlib.sha256(f"{game_guid}:{completed_rounds}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _to_move(action: Action) -> Move:
    if action.is_pass:
        return PASS_MOVE
    return action.to_move(BOT_PLAYER)


def _select_action(board, policy: _PolicyLike | None, rng: random.Random, move_index: int) -> Action:
    actions = legal_actions(board, BOT_PLAYER)
    if not actions:
        return Action.pass_action()

    if policy is None:
        return heuristic_action(board, BOT_PLAYER, rng)

    state = state_key(board, BOT_PLAYER, move_index=move_index)
    if not policy.has_state(state):
        return heuristic_action(board, BOT_PLAYER, rng)

    action_key = policy.best_action(state, [action.key for action in actions], rng=rng)
    return Action.from_key(action_key)


def plan_ml_move_trio(board, checkpoint_path: str, game_guid: str, completed_rounds: int) -> list[Move]:
    policy = _load_policy(checkpoint_path)
    rng = random.Random(seed_for_game_round(game_guid, completed_rounds))
    planning_board = clone_board_for_planning(board)
    moves: list[Move] = []

    for move_index in range(MOVES_PER_ROUND):
        action = _select_action(planning_board, policy, rng, move_index=move_index)
        apply_planned_action(planning_board, BOT_PLAYER, action)
        moves.append(_to_move(action))

    return moves
