import argparse
import random

from allsfair.exceptions import ImproperlyFormattedMove, InvalidMove
from ml.action_space import Action, legal_actions
from ml.env import SimultaneousGameEnv
from ml.opponents import heuristic_action
from ml.planning import apply_planned_action, clone_board_for_planning
from ml.policy import TabularQPolicy
from ml.rounds import resolve_max_rounds
from ml.state import state_key
from allsfair.models import Move

DEFAULT_ACTION = Action.pass_action()
MOVES_PER_ROUND = 3


def _bot_action(
    board,
    player: int,
    policy: TabularQPolicy,
    rng: random.Random,
    move_index: int,
    hybrid: bool,
) -> Action:
    actions = legal_actions(board, player)
    if not actions:
        return DEFAULT_ACTION

    key = state_key(board, player, move_index=move_index)
    if hybrid and not policy.has_state(key):
        return heuristic_action(board, player, rng)

    action_key = policy.best_action(key, [action.key for action in actions], rng=rng)
    return Action.from_key(action_key)


def _prompt_trio_action(player: int) -> Action:
    while True:
        move_str = input(f"Your move as player {player} (e.g. a1b): ").strip().lower()
        try:
            move = Move(move_str)
        except (ImproperlyFormattedMove, InvalidMove) as exc:
            print(f"Invalid format: {exc}")
            continue
        return Action.from_move(move, player)


def _prompt_move_trio(player: int) -> list[Action]:
    moves: list[Action] = []
    print("Enter your 3 planned moves for this round.")
    for i in range(MOVES_PER_ROUND):
        moves.append(_prompt_trio_action(player))
        print(f"Accepted move {i + 1}/{MOVES_PER_ROUND}: {moves[-1].to_move(player)}")
    return moves


def play(
    policy: TabularQPolicy,
    human_player: int,
    max_rounds: int,
    seed: int,
    hybrid: bool,
    step_limit_mode: str,
):
    effective_max_steps = max_rounds * MOVES_PER_ROUND

    rng = random.Random(seed)
    bot_player = 2 if human_player == 1 else 1

    env = SimultaneousGameEnv(
        max_steps=effective_max_steps,
        step_limit_mode=step_limit_mode,
    )

    for round_idx in range(max_rounds):
        print("\nCurrent board:")
        print(env.board)

        human_moves = _prompt_move_trio(human_player)
        bot_plan_board = clone_board_for_planning(env.board)
        bot_actions = []
        for slot in range(MOVES_PER_ROUND):
            bot_action = _bot_action(
                bot_plan_board,
                bot_player,
                policy,
                rng,
                move_index=slot,
                hybrid=hybrid,
            )
            bot_actions.append(bot_action)
            apply_planned_action(bot_plan_board, bot_player, bot_action)
        print("Both players have locked in their 3 moves.")
        print("Resolving round...")

        transition = None
        for slot, (human_action, bot_action) in enumerate(zip(human_moves, bot_actions), start=1):
            human_label = "pass" if human_action.is_pass else str(human_action.to_move(human_player))
            bot_label = "pass" if bot_action.is_pass else str(bot_action.to_move(bot_player))
            print(f"Resolving pair {slot}/{MOVES_PER_ROUND}: you {human_label}, opponent {bot_label}")

            if human_player == 1:
                transition = env.step(human_action, bot_action)
            else:
                transition = env.step(bot_action, human_action)

            print("Board after pair resolution:")
            print(env.board)

            if transition.done:
                break

        if transition and transition.done:
            print("\nFinal board:")
            print(env.board)
            if transition.winner == 0:
                print("Game ended in a draw.")
            elif transition.winner == human_player:
                print("You win.")
            else:
                print("Bot wins.")
            return

        print(f"Round {round_idx + 1} resolved.")

    print("Reached max step limit. Draw.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play against a trained policy")
    parser.add_argument("--checkpoint", default="checkpoints/tabular_q.json")
    parser.add_argument("--human-player", type=int, choices=[1, 2], default=1)
    limit_group = parser.add_mutually_exclusive_group()
    limit_group.add_argument("--max-rounds", type=int, default=None)
    limit_group.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--step-limit-mode", choices=["draw", "tiebreak"], default="draw")
    return parser


def main():
    args = _build_parser().parse_args()
    policy = TabularQPolicy.load(args.checkpoint)
    max_rounds = resolve_max_rounds(
        max_rounds=args.max_rounds,
        max_steps=args.max_steps,
        moves_per_round=MOVES_PER_ROUND,
    )
    play(
        policy=policy,
        human_player=args.human_player,
        max_rounds=max_rounds,
        seed=args.seed,
        hybrid=args.hybrid,
        step_limit_mode=args.step_limit_mode,
    )


if __name__ == "__main__":
    main()
