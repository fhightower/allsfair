import argparse
import random
import sys
from pathlib import Path

from ml.action_space import Action, legal_actions
from ml.env import SimultaneousGameEnv
from ml.opponents import heuristic_action, random_action
from ml.policy import TabularQPolicy
from ml.rounds import resolve_max_rounds
from ml.state import state_key

DEFAULT_ACTION = Action.pass_action()
MOVES_PER_ROUND = 3


def _epsilon_for_episode(episode: int, total_episodes: int, start: float, end: float) -> float:
    if total_episodes <= 1:
        return end
    progress = episode / (total_episodes - 1)
    return start + (end - start) * progress


def _policy_action(
    board,
    player: int,
    policy: TabularQPolicy,
    epsilon: float,
    rng: random.Random,
    move_index: int,
) -> Action:
    actions = legal_actions(board, player)
    if not actions:
        return DEFAULT_ACTION

    state = state_key(board, player, move_index=move_index)
    action_key = policy.choose_action(
        state_key=state,
        legal_action_keys=[action.key for action in actions],
        rng=rng,
        epsilon=epsilon,
    )
    return Action.from_key(action_key)


def _opponent_action(
    board,
    player: int,
    kind: str,
    policy: TabularQPolicy,
    rng: random.Random,
    move_index: int,
) -> Action:
    if kind == "random":
        return random_action(board, player, rng)
    if kind == "heuristic":
        return heuristic_action(board, player, rng)
    if kind == "self":
        return _policy_action(
            board,
            player,
            policy,
            epsilon=0.05,
            rng=rng,
            move_index=move_index,
        )

    msg = f"Unsupported opponent type: {kind}"
    raise ValueError(msg)


def _sample_opponent_kind(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.45:
        return "self"
    if roll < 0.75:
        return "heuristic"
    return "random"


def _render_progress_bar(
    completed: int,
    total: int,
    learner_wins: int,
    draws: int,
    state_count: int,
    width: int = 32,
):
    safe_total = max(1, total)
    ratio = completed / safe_total
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    win_rate = learner_wins / completed if completed else 0.0
    draw_rate = draws / completed if completed else 0.0
    percent = ratio * 100
    msg = (
        f"\r[{bar}] {completed}/{total} {percent:6.2f}% "
        f"win={win_rate:.3f} draw={draw_rate:.3f} states={state_count}"
    )
    sys.stdout.write(msg)
    sys.stdout.flush()


def train(
    episodes: int,
    max_rounds: int,
    alpha: float,
    gamma: float,
    epsilon_start: float,
    epsilon_end: float,
    seed: int,
    checkpoint_path: str,
    step_limit_mode: str,
    resume_from: str | None,
):
    effective_max_steps = max_rounds * MOVES_PER_ROUND

    rng = random.Random(seed)
    initial_state_count = 0
    if resume_from:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            msg = f"Resume checkpoint not found: {resume_from}"
            raise ValueError(msg)
        policy = TabularQPolicy.load(resume_from)
        policy.alpha = alpha
        policy.gamma = gamma
        initial_state_count = len(policy.q_table)
        print(f"Resuming from: {resume_from} (states={initial_state_count})")
    else:
        policy = TabularQPolicy(alpha=alpha, gamma=gamma)

    env = SimultaneousGameEnv(
        max_steps=effective_max_steps,
        step_limit_mode=step_limit_mode,
    )

    learner_wins = 0
    draws = 0

    for episode in range(episodes):
        env.reset()
        epsilon = _epsilon_for_episode(episode, episodes, epsilon_start, epsilon_end)

        learner_player = 1 if rng.random() < 0.5 else 2
        opponent_player = 2 if learner_player == 1 else 1
        opponent_kind = _sample_opponent_kind(rng)

        done = False
        for _ in range(max_rounds):
            for slot in range(MOVES_PER_ROUND):
                # Observe actual board state
                current_state = state_key(env.board, learner_player, move_index=slot)
                legal = legal_actions(env.board, learner_player)
                legal_keys = [action.key for action in legal] if legal else [DEFAULT_ACTION.key]

                chosen_key = policy.choose_action(
                    state_key=current_state,
                    legal_action_keys=legal_keys,
                    rng=rng,
                    epsilon=epsilon,
                )
                learner_action = Action.from_key(chosen_key)
                opponent_action = _opponent_action(
                    env.board,
                    opponent_player,
                    opponent_kind,
                    policy=policy,
                    rng=rng,
                    move_index=slot,
                )

                # Execute on actual board
                if learner_player == 1:
                    transition = env.step(learner_action, opponent_action)
                    reward = transition.reward_p1
                else:
                    transition = env.step(opponent_action, learner_action)
                    reward = transition.reward_p2

                # Compute next state from actual board
                if transition.done:
                    next_state = None
                    next_legal_keys = None
                else:
                    next_slot = slot + 1 if slot + 1 < MOVES_PER_ROUND else 0
                    next_state = state_key(env.board, learner_player, move_index=next_slot)
                    next_legal = legal_actions(env.board, learner_player)
                    next_legal_keys = [a.key for a in next_legal] if next_legal else [DEFAULT_ACTION.key]

                policy.update(
                    state_key=current_state,
                    action_key=learner_action.key,
                    reward=reward,
                    next_state_key=next_state,
                    next_legal_action_keys=next_legal_keys,
                )

                if transition.done:
                    done = True
                    if transition.winner == learner_player:
                        learner_wins += 1
                    elif transition.winner == 0:
                        draws += 1
                    break

            if done:
                break

        _render_progress_bar(
            completed=episode + 1,
            total=episodes,
            learner_wins=learner_wins,
            draws=draws,
            state_count=len(policy.q_table),
        )

    print()

    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    policy.save(
        checkpoint_path,
        metadata={
            "episodes": episodes,
            "max_rounds": max_rounds,
            "max_steps_effective": effective_max_steps,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "seed": seed,
            "step_limit_mode": step_limit_mode,
            "resume_from": resume_from or "",
            "initial_state_count": initial_state_count,
            "learner_win_rate": learner_wins / episodes if episodes else 0.0,
            "draw_rate": draws / episodes if episodes else 0.0,
        },
    )

    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Final states learned: {len(policy.q_table)}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a tabular Q agent for All's Fair")
    parser.add_argument("--episodes", type=int, default=15000)
    limit_group = parser.add_mutually_exclusive_group()
    limit_group.add_argument("--max-rounds", type=int, default=None)
    limit_group.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=0.30)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--step-limit-mode", choices=["draw", "tiebreak"], default="draw")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--checkpoint", default="checkpoints/tabular_q.json")
    return parser


def main():
    args = _build_parser().parse_args()
    max_rounds = resolve_max_rounds(
        max_rounds=args.max_rounds,
        max_steps=args.max_steps,
        moves_per_round=MOVES_PER_ROUND,
    )
    train(
        episodes=args.episodes,
        max_rounds=max_rounds,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        step_limit_mode=args.step_limit_mode,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()
