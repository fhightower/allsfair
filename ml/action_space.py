from dataclasses import dataclass

from allsfair.models import Move

from ml.constants import mirror_node

PASS_ACTION_KEY = "pass"
PASS_SENTINEL = "-"


@dataclass(frozen=True)
class Action:
    start: str
    troops: int
    end: str

    @property
    def is_pass(self) -> bool:
        return self.start == PASS_SENTINEL and self.end == PASS_SENTINEL and self.troops == 0

    @classmethod
    def pass_action(cls) -> "Action":
        return cls(start=PASS_SENTINEL, troops=0, end=PASS_SENTINEL)

    def to_move(self, player: int) -> Move:
        if self.is_pass:
            msg = "Pass action cannot be converted directly to Move."
            raise ValueError(msg)
        if player == 1:
            start, end = self.start, self.end
        else:
            start, end = mirror_node(self.start), mirror_node(self.end)
        return Move(f"{start}{self.troops}{end}")

    @classmethod
    def from_move(cls, move: Move, player: int) -> "Action":
        if player == 1:
            start, end = move.start, move.end
        else:
            start, end = mirror_node(move.start), mirror_node(move.end)
        return cls(start=start, troops=move.troop_count, end=end)

    @property
    def key(self) -> str:
        if self.is_pass:
            return PASS_ACTION_KEY
        return f"{self.start}{self.troops}{self.end}"

    @classmethod
    def from_key(cls, key: str) -> "Action":
        if key == PASS_ACTION_KEY:
            return cls.pass_action()
        move = Move(key)
        return cls(start=move.start, troops=move.troop_count, end=move.end)


def _troop_options(troop_count: int, max_troops_per_action: int) -> list[int]:
    capped = min(troop_count, max_troops_per_action)
    options = list(range(1, capped + 1))
    if troop_count > max_troops_per_action:
        options.append(troop_count)
    return options


def legal_actions(board, player: int, max_troops_per_action: int = 8) -> list[Action]:
    actions: list[Action] = []

    for start in board.populated_squares_owned(player):
        node = board.state[start]
        for end in node.neighbors:
            for troops in _troop_options(node.troop_count, max_troops_per_action):
                move = Move(f"{start}{troops}{end}")
                actions.append(Action.from_move(move, player))

    # keep deterministic ordering for stable training/evaluation behavior
    actions.sort(key=lambda action: action.key)
    return actions
