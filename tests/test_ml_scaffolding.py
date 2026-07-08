from ml.action_space import Action, PASS_ACTION_KEY, legal_actions
from ml.env import SimultaneousGameEnv
from ml.planning import apply_planned_action, clone_board_for_planning
from ml.policy import TabularQPolicy
from ml.rounds import DEFAULT_MAX_ROUNDS, resolve_max_rounds
from ml.state import state_key
from ml.train import train


def test_legal_actions_starting_position_player_1():
    env = SimultaneousGameEnv()
    actions = legal_actions(env.board, 1)

    assert len(actions) == 6
    assert Action.from_key("a1b") in actions
    assert Action.from_key("a3d") in actions


def test_action_from_move_canonicalizes_for_player_2():
    action = Action.from_key("a2b")
    real_move = action.to_move(player=2)

    assert str(real_move) == "i2h"
    assert Action.from_move(real_move, player=2) == action


def test_pass_action_roundtrips_from_key():
    action = Action.from_key(PASS_ACTION_KEY)

    assert action.is_pass is True
    assert action.key == PASS_ACTION_KEY


def test_env_applies_simultaneous_moves():
    env = SimultaneousGameEnv()

    transition = env.step(Action.from_key("a3b"), Action.from_key("a3d"))

    assert transition.done is False
    assert env.board.state["b"].owner == 1
    assert env.board.state["b"].troop_count == 3
    assert env.board.state["f"].owner == 2
    assert env.board.state["f"].troop_count == 3


def test_env_allows_pass_actions():
    env = SimultaneousGameEnv(max_steps=1, step_limit_mode="draw")
    env.board.state["a"].troop_count = 4
    env.board.state["i"].troop_count = 1

    transition = env.step(Action.pass_action(), Action.pass_action())

    assert transition.done is True
    assert transition.winner == 0


def test_env_step_limit_tiebreak_assigns_winner():
    env = SimultaneousGameEnv(max_steps=1, step_limit_mode="tiebreak")
    env.board.state["a"].troop_count = 4
    env.board.state["i"].troop_count = 1

    transition = env.step(Action.pass_action(), Action.pass_action())

    assert transition.done is True
    assert transition.winner == 1


def test_state_key_is_canonicalized_by_perspective():
    env = SimultaneousGameEnv()

    p1_state = state_key(env.board, player=1, move_index=0)
    p2_state = state_key(env.board, player=2, move_index=0)

    assert p1_state == p2_state


def test_planned_action_updates_future_legal_options():
    env = SimultaneousGameEnv()
    plan_board = clone_board_for_planning(env.board)

    apply_planned_action(plan_board, 1, Action.from_key("a3b"))
    actions = legal_actions(plan_board, 1)

    assert Action.from_key("b3e") in actions


def test_planning_allows_move_from_newly_captured_enemy_square():
    env = SimultaneousGameEnv()
    board = clone_board_for_planning(env.board)
    for node in board.state.values():
        node.owner = 0
        node.troop_count = 0

    board.state["a"].owner = 1
    board.state["a"].troop_count = 4
    board.state["b"].owner = 2
    board.state["b"].troop_count = 1

    apply_planned_action(board, 1, Action.from_key("a2b"))
    actions = legal_actions(board, 1)

    assert any(action.start == "b" and action.end == "e" for action in actions)


def test_resolve_max_rounds_uses_default():
    rounds = resolve_max_rounds(
        max_rounds=None,
        max_steps=None,
        moves_per_round=3,
    )
    assert rounds == DEFAULT_MAX_ROUNDS


def test_resolve_max_rounds_from_steps():
    rounds = resolve_max_rounds(
        max_rounds=None,
        max_steps=120,
        moves_per_round=3,
    )
    assert rounds == 40


def test_resolve_max_rounds_rejects_non_divisible_steps():
    try:
        resolve_max_rounds(
            max_rounds=None,
            max_steps=121,
            moves_per_round=3,
        )
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("Expected ValueError for non-divisible max_steps")


def test_train_resume_from_checkpoint_keeps_and_extends_state(tmp_path):
    first_checkpoint = tmp_path / "first.json"
    resumed_checkpoint = tmp_path / "resumed.json"

    train(
        episodes=2,
        max_rounds=2,
        alpha=0.15,
        gamma=0.95,
        epsilon_start=0.2,
        epsilon_end=0.1,
        seed=7,
        checkpoint_path=str(first_checkpoint),
        step_limit_mode="draw",
        resume_from=None,
    )
    first_policy = TabularQPolicy.load(str(first_checkpoint))
    first_state_count = len(first_policy.q_table)
    assert first_state_count > 0

    train(
        episodes=2,
        max_rounds=2,
        alpha=0.15,
        gamma=0.95,
        epsilon_start=0.2,
        epsilon_end=0.1,
        seed=8,
        checkpoint_path=str(resumed_checkpoint),
        step_limit_mode="draw",
        resume_from=str(first_checkpoint),
    )
    resumed_policy = TabularQPolicy.load(str(resumed_checkpoint))
    resumed_state_count = len(resumed_policy.q_table)

    assert resumed_state_count >= first_state_count
