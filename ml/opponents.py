import random

from ml.action_space import Action, legal_actions
from ml.constants import DIST_TO_HOME

DEFAULT_ACTION = Action.pass_action()


def random_action(board, player: int, rng: random.Random) -> Action:
    actions = legal_actions(board, player)
    if not actions:
        return DEFAULT_ACTION
    return rng.choice(actions)


def heuristic_action(board, player: int, rng: random.Random) -> Action:
    actions = legal_actions(board, player)
    if not actions:
        return DEFAULT_ACTION
    opponent = 2 if player == 1 else 1

    best_score = None
    best_actions: list[Action] = []

    for action in actions:
        real_move = action.to_move(player)
        destination = board.state[real_move.end]
        start_distance = DIST_TO_HOME[player][real_move.start]
        end_distance = DIST_TO_HOME[player][real_move.end]

        score = 0.0
        score += (start_distance - end_distance) * 1.2
        score += action.troops * 0.08

        if destination.owner == opponent:
            score += min(action.troops, destination.troop_count) * 0.6
            if action.troops >= destination.troop_count:
                score += 1.0
        elif destination.owner == 0:
            score += 0.45

        if real_move.end == ("i" if player == 1 else "a"):
            score += 1.5

        if best_score is None or score > best_score:
            best_score = score
            best_actions = [action]
        elif score == best_score:
            best_actions.append(action)

    return rng.choice(best_actions)
