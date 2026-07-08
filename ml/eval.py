import argparse
import random

from ml.action_space import Action, legal_actions
from ml.env import SimultaneousGameEnv
from ml.opponents import heuristic_action, random_action
from ml.policy import TabularQPolicy
from ml.rounds import resolve_max_rounds
from ml.state import state_key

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


def _opponent_action(kind: str, board, player: int, rng: random.Random) -> Action:
    if kind == "random":
        return random_action(board, player, rng)
    if kind == "heuristic":
        return heuristic_action(board, player, rng)
    msg = f"Unsupported opponent type: {kind}"
    raise ValueError(msg)


def evaluate(
    policy: TabularQPolicy,
    games: int,
    max_rounds: int,
    opponent: str,
    seed: int,
    hybrid: bool,
    step_limit_mode: str,
):
    effective_max_steps = max_rounds * MOVES_PER_ROUND
    rng = random.Random(seed)
    wins = losses = draws = 0

    for i in range(games):
        env = SimultaneousGameEnv(
            max_steps=effective_max_steps,
            step_limit_mode=step_limit_mode,
        )
        bot_player = 1 if i % 2 == 0 else 2
        opp_player = 2 if bot_player == 1 else 1

        done = False
        for _ in range(max_rounds):
            for slot in range(MOVES_PER_ROUND):
                bot_action = _bot_action(
                    env.board,
                    bot_player,
                    policy,
                    rng,
                    move_index=slot,
                    hybrid=hybrid,
                )
                opp_action = _opponent_action(opponent, env.board, opp_player, rng)

                if bot_player == 1:
                    transition = env.step(bot_action, opp_action)
                else:
                    transition = env.step(opp_action, bot_action)

                if transition.done:
                    done = True
                    if transition.winner == bot_player:
                        wins += 1
                    elif transition.winner == 0:
                        draws += 1
                    else:
                        losses += 1
                    break

            if done:
                break
        else:
            draws += 1

    total = wins + losses + draws
    print(f"Opponent: {opponent}")
    print(f"Games: {total}")
    print(f"Wins: {wins} ({wins / total:.2%})")
    print(f"Losses: {losses} ({losses / total:.2%})")
    print(f"Draws: {draws} ({draws / total:.2%})")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained policy")
    parser.add_argument("--checkpoint", default="checkpoints/tabular_q.json")
    parser.add_argument("--games", type=int, default=200)
    limit_group = parser.add_mutually_exclusive_group()
    limit_group.add_argument("--max-rounds", type=int, default=None)
    limit_group.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--opponent", choices=["random", "heuristic"], default="heuristic")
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
    evaluate(
        policy=policy,
        games=args.games,
        max_rounds=max_rounds,
        opponent=args.opponent,
        seed=args.seed,
        hybrid=args.hybrid,
        step_limit_mode=args.step_limit_mode,
    )


if __name__ == "__main__":
    main()
