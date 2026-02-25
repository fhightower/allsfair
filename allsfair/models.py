import re
from copy import deepcopy
from dataclasses import dataclass
from itertools import batched
from typing import Any

from .exceptions import ImproperlyFormattedMove, InvalidMove

TEAM_1_DESIGNATION = 1
TEAM_2_DESIGNATION = 2

TEAM_1_HOME_SQUARE = "a"
TEAM_2_HOME_SQUARE = "i"


@dataclass
class Node:
    neighbors: list[str]
    owner: int = 0
    troop_count: int = 0


starting_board = {
    "a": Node(neighbors=["b", "d"], owner=TEAM_1_DESIGNATION, troop_count=3),
    "b": Node(neighbors=["a", "c", "e"]),
    "c": Node(neighbors=["b", "f"]),
    "d": Node(neighbors=["a", "e", "g"]),
    "e": Node(neighbors=["b", "d", "f", "h"]),
    "f": Node(neighbors=["c", "e", "i"]),
    "g": Node(neighbors=["d", "h"]),
    "h": Node(neighbors=["e", "g", "i"]),
    "i": Node(neighbors=["f", "h"], owner=TEAM_2_DESIGNATION, troop_count=3),
}


@dataclass
class Game:
    game_guid: str
    player_1_secret: str
    player_2_secret: str


class Move:
    start: str
    troop_count: int
    end: str

    def __init__(self, move_str: str):
        move_str_pattern = r"^([A-Za-z]+)(\d+)([A-Za-z]+)"
        match = re.match(move_str_pattern, move_str)
        if match:
            self.start, troop_count, self.end = match.groups()
            self.troop_count = int(troop_count)
            if not self.is_move_valid():
                raise InvalidMove(move_str)
        else:
            raise ImproperlyFormattedMove(move_str)

    def is_move_valid(self) -> bool:
        if self.end not in starting_board[self.start].neighbors:
            return False
        return True

    def __str__(self) -> str:
        return f"{self.start}{self.troop_count}{self.end}"


class MovePair:
    is_swap: bool
    team_1_move: Move
    team_2_move: Move

    def __init__(self, team_1_move: Move, team_2_move: Move):
        self.team_1_move = team_1_move
        self.team_2_move = team_2_move
        self.is_swap = (
            team_1_move.end == team_2_move.start
            and team_2_move.end == team_1_move.start
        )
        self.is_collision = team_1_move.end == team_2_move.end

    def __str__(self) -> str:
        return f"{self.team_1_move} + {self.team_2_move}"


class Board:
    state: dict[str, Node]
    starting_state: dict[str, Node]
    history: list[dict[str, Any]]

    def __init__(self):
        self.state = {
            "a": Node(neighbors=["b", "d"], owner=TEAM_1_DESIGNATION, troop_count=3),
            "b": Node(neighbors=["a", "c", "e"]),
            "c": Node(neighbors=["b", "f"]),
            "d": Node(neighbors=["a", "e", "g"]),
            "e": Node(neighbors=["b", "d", "f", "h"]),
            "f": Node(neighbors=["c", "e", "i"]),
            "g": Node(neighbors=["d", "h"]),
            "h": Node(neighbors=["e", "g", "i"]),
            "i": Node(neighbors=["f", "h"], owner=TEAM_2_DESIGNATION, troop_count=3),
        }
        self.starting_state = deepcopy(self.state)
        self.history = []

    def __str__(self) -> str:
        s = ""
        for row in batched(self.state.items(), 3):
            for name, node in row:
                s += f"| {name}: {node.owner} {node.troop_count} "
            s += "|\n"
        return s

    def _state_to_html_table(self, state: dict[str, Node]) -> str:
        s = "<table>"
        for row in batched(state.items(), 3):
            s += "<tr>"
            for name, node in row:
                s += f"<td class='player{node.owner}'>{name}: {node.troop_count}</td>"
            s += "</tr>"
        s += "</table>"
        return s

    def _history_to_html(self) -> str:
        s = self._state_to_html_table(self.starting_state)
        s += "<div class='move-pair'>Starting board</div><br>"
        for entry in reversed(self.history):
            state = entry["state"]
            move_pair = entry["move_pair"]
            s += self._state_to_html_table(state)
            s += f"<div class='move-pair'>Moves: P1 {move_pair.team_1_move}, P2 {move_pair.team_2_move}</div><br>"
        return s

    def to_html_table(self) -> str:
        s = ""
        if winner := self.winner:
            s += f"Winner is team <span class='player{winner}'>{winner}</span>"

        s += self._state_to_html_table(self.state)

        s += "<br><details>"
        s += "<summary>History</summary>"
        s += self._history_to_html()
        s += "</details>"

        # style the tables such that the background color of the cell is the color of the team
        s += """
        <style>
            table {
                border-collapse: collapse;
            }
            td {
                border: 1px solid black;
                padding: 8px;
            }
            .player1 {
                background-color: #39FF14;
            }
            .player2 {
                background-color: #FF142A;
                color: white;
            }
            .move-pair {
                margin: 4px 0 10px 0;
                font-family: monospace;
            }
        </style>
        """
        return s

    def _is_move_possible(self, move: Move, team_designation: int) -> bool:
        starting_node = self.state[move.start]

        if starting_node.owner != team_designation:
            return False
        elif move.troop_count > starting_node.troop_count:
            # If you wanted to move more than is actually in the square, move everything in the square
            move.troop_count = starting_node.troop_count

        return True

    def _remove_troops_from_start(self, move: Move):
        self.state[move.start].troop_count -= move.troop_count

    def _apply_move(self, move: Move, team_designation: int):
        if move.troop_count < 1:
            return

        destination = self.state[move.end]

        if destination.owner in (team_designation, 0):
            destination.owner = team_designation
            destination.troop_count += move.troop_count
        else:
            destination.troop_count -= move.troop_count
            if destination.troop_count < 0:
                destination.owner = team_designation
                destination.troop_count = abs(destination.troop_count)

    def apply_move_pair(self, moves: MovePair):
        if not self._is_move_possible(moves.team_1_move, TEAM_1_DESIGNATION):
            moves.team_1_move.troop_count = 0
        if not self._is_move_possible(moves.team_2_move, TEAM_2_DESIGNATION):
            moves.team_2_move.troop_count = 0

        self._remove_troops_from_start(moves.team_1_move)
        self._remove_troops_from_start(moves.team_2_move)

        if moves.is_swap or moves.is_collision:
            # Keep only the move with the greater troop_count
            if moves.team_1_move.troop_count == moves.team_2_move.troop_count:
                self.history.insert(
                    0, {"state": deepcopy(self.state), "move_pair": deepcopy(moves)}
                )
                return self.state
            elif moves.team_1_move.troop_count > moves.team_2_move.troop_count:
                moves.team_1_move.troop_count -= moves.team_2_move.troop_count
                moves.team_2_move.troop_count = 0
            else:
                moves.team_2_move.troop_count -= moves.team_1_move.troop_count
                moves.team_1_move.troop_count = 0

        self._apply_move(moves.team_1_move, TEAM_1_DESIGNATION)
        self._apply_move(moves.team_2_move, TEAM_2_DESIGNATION)
        self.history.insert(
            0, {"state": deepcopy(self.state), "move_pair": deepcopy(moves)}
        )

        return self.state

    def _squares_owned(self, team_designation: int) -> int:
        return len([1 for i in self.state.values() if i.owner == team_designation])

    def populated_squares_owned(self, team_designation: int) -> list[str]:
        return [
            name
            for name, node in self.state.items()
            if node.owner == team_designation and node.troop_count > 0
        ]

    @property
    def winner(self) -> int:
        winner = 0

        team_1_base_taken = self.state[TEAM_1_HOME_SQUARE].owner == TEAM_2_DESIGNATION
        team_2_base_taken = self.state[TEAM_2_HOME_SQUARE].owner == TEAM_1_DESIGNATION

        team_1_squares_owned = len(self.populated_squares_owned(TEAM_1_DESIGNATION))
        team_2_squares_owned = len(self.populated_squares_owned(TEAM_2_DESIGNATION))

        team_1_wins = team_2_base_taken and not team_2_squares_owned
        team_2_wins = team_1_base_taken and not team_1_squares_owned

        if team_1_wins:
            return TEAM_1_DESIGNATION
        elif team_2_wins:
            return TEAM_2_DESIGNATION

        return winner

    def restock(self):
        """To be called after all move pairs are applied."""
        team_1_squares_owned = self._squares_owned(TEAM_1_DESIGNATION)
        team_2_squares_owned = self._squares_owned(TEAM_2_DESIGNATION)

        if winner := self.winner:
            print(f"Winner is {winner}")
            return

        if self.state[TEAM_1_HOME_SQUARE].owner == TEAM_1_DESIGNATION:
            self.state[TEAM_1_HOME_SQUARE].troop_count += team_1_squares_owned
        if self.state[TEAM_2_HOME_SQUARE].owner == TEAM_2_DESIGNATION:
            self.state[TEAM_2_HOME_SQUARE].troop_count += team_2_squares_owned
