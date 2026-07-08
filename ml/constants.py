from collections import deque

from allsfair.models import TEAM_1_HOME_SQUARE, TEAM_2_HOME_SQUARE, starting_board

NODE_ORDER = tuple(starting_board.keys())
NODE_MIRROR_MAP = {
    "a": "i",
    "b": "h",
    "c": "g",
    "d": "f",
    "e": "e",
    "f": "d",
    "g": "c",
    "h": "b",
    "i": "a",
}


def mirror_node(node: str) -> str:
    return NODE_MIRROR_MAP[node]


def enemy_home_for_player(player: int) -> str:
    if player == 1:
        return TEAM_2_HOME_SQUARE
    return TEAM_1_HOME_SQUARE


def distances_to(target: str) -> dict[str, int]:
    distances = {target: 0}
    queue = deque([target])

    while queue:
        node = queue.popleft()
        for neighbor in starting_board[node].neighbors:
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)

    return distances


DIST_TO_HOME = {
    1: distances_to(TEAM_2_HOME_SQUARE),
    2: distances_to(TEAM_1_HOME_SQUARE),
}
