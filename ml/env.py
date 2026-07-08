from dataclasses import dataclass

from allsfair.models import Board, Move, MovePair

from ml.action_space import Action
from ml.state import board_score


@dataclass
class Transition:
    reward_p1: float
    reward_p2: float
    done: bool
    winner: int


class SimultaneousGameEnv:
    def __init__(self, max_steps: int = 200, step_limit_mode: str = "draw"):
        if step_limit_mode not in {"draw", "tiebreak"}:
            msg = f"Unsupported step_limit_mode: {step_limit_mode}"
            raise ValueError(msg)
        self.max_steps = max_steps
        self.step_limit_mode = step_limit_mode
        self.board = Board()
        self.step_count = 0

    def reset(self):
        self.board = Board()
        self.step_count = 0
        return self.board

    def _to_engine_move(self, action: Action, player: int) -> Move:
        if action.is_pass:
            # Valid no-op placeholder moves for each player.
            return Move("a0b" if player == 1 else "i0h")
        return action.to_move(player=player)

    def step(self, action_p1: Action, action_p2: Action) -> Transition:
        pre_score_p1 = board_score(self.board, player=1)
        pre_score_p2 = board_score(self.board, player=2)

        move_pair = MovePair(
            self._to_engine_move(action_p1, player=1),
            self._to_engine_move(action_p2, player=2),
        )
        self.board.apply_move_pair(move_pair)

        self.step_count += 1
        if self.step_count % 3 == 0 and not self.board.winner:
            self.board.restock()

        post_score_p1 = board_score(self.board, player=1)
        post_score_p2 = board_score(self.board, player=2)

        winner = self.board.winner
        reached_step_limit = self.step_count >= self.max_steps

        if not winner and reached_step_limit and self.step_limit_mode == "tiebreak":
            if post_score_p1 > post_score_p2:
                winner = 1
            elif post_score_p2 > post_score_p1:
                winner = 2

        done = bool(winner) or reached_step_limit

        if winner == 1:
            reward_p1, reward_p2 = 1.0, -1.0
        elif winner == 2:
            reward_p1, reward_p2 = -1.0, 1.0
        elif done and winner == 0:
            reward_p1, reward_p2 = 0.0, 0.0
        else:
            reward_p1 = 0.10 * (post_score_p1 - pre_score_p1)
            reward_p2 = 0.10 * (post_score_p2 - pre_score_p2)

        return Transition(reward_p1=reward_p1, reward_p2=reward_p2, done=done, winner=winner)
