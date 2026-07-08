from copy import deepcopy

from ml.action_space import Action


def clone_board_for_planning(board):
    return deepcopy(board)


def apply_planned_action(board, player: int, action: Action) -> bool:
    """Apply an action to a planning board using engine semantics."""
    if action.is_pass:
        return True
    move = action.to_move(player)
    start = board.state[move.start]
    if start.owner != player or start.troop_count <= 0:
        return False
    move.troop_count = min(move.troop_count, start.troop_count)
    board.state[move.start].troop_count -= move.troop_count
    board._apply_move(move, player)
    return True
