from allsfair.models import TEAM_1_DESIGNATION, TEAM_2_DESIGNATION

from ml.constants import NODE_ORDER, enemy_home_for_player, mirror_node

MAX_TROOP_BUCKET = 20


def _owner_from_perspective(owner: int, player: int) -> int:
    if owner == 0:
        return 0
    if player == TEAM_1_DESIGNATION:
        return owner
    return TEAM_1_DESIGNATION if owner == TEAM_2_DESIGNATION else TEAM_2_DESIGNATION


def _canonical_node(node: str, player: int) -> str:
    if player == TEAM_1_DESIGNATION:
        return node
    return mirror_node(node)


def board_features(board, player: int) -> tuple[int, ...]:
    values: list[int] = []

    # Include per-node ownership and bucketed troop count in canonical orientation.
    for node in NODE_ORDER:
        real_node = _canonical_node(node, player)
        square = board.state[real_node]
        values.append(_owner_from_perspective(square.owner, player))
        values.append(min(square.troop_count, MAX_TROOP_BUCKET))

    return tuple(values)


def state_key(board, player: int, move_index: int) -> str:
    values = list(board_features(board, player))
    values.append(move_index % 3)

    enemy_home = enemy_home_for_player(player)
    values.append(1 if board.state[enemy_home].owner == player else 0)
    return ",".join(str(value) for value in values)


def board_score(board, player: int) -> int:
    opponent = TEAM_2_DESIGNATION if player == TEAM_1_DESIGNATION else TEAM_1_DESIGNATION

    own_troops = sum(node.troop_count for node in board.state.values() if node.owner == player)
    opp_troops = sum(node.troop_count for node in board.state.values() if node.owner == opponent)

    own_home = "a" if player == TEAM_1_DESIGNATION else "i"
    opp_home = "i" if player == TEAM_1_DESIGNATION else "a"

    own_home_safe = 1 if board.state[own_home].owner == player else 0
    opp_home_taken = 1 if board.state[opp_home].owner == player else 0

    return (own_troops - opp_troops) + (3 * opp_home_taken) + (2 * own_home_safe)
