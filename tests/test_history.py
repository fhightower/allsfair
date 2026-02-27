from allsfair.models import Board, Move, MovePair


def _reset_board(board: Board):
    for node in board.state.values():
        node.owner = 0
        node.troop_count = 0


def test_history_shows_each_move_pair_once_with_moves():
    board = Board()
    board.apply_move_pair(MovePair(Move("a3b"), Move("i3f")))
    board.apply_move_pair(MovePair(Move("b3e"), Move("f3c")))

    assert len(board.history) == 2

    html = board.to_html_table()
    assert html.count("Moves: P1") == 2
    assert "Moves: P1 b3e, P2 f3c" in html
    assert "Moves: P1 a3b, P2 i3f" in html


def test_history_is_instance_scoped():
    board_1 = Board()
    board_1.apply_move_pair(MovePair(Move("a3b"), Move("i3f")))

    board_2 = Board()
    assert len(board_2.history) == 0


def test_history_snapshot_is_post_move_state():
    board = Board()
    board.apply_move_pair(MovePair(Move("a3b"), Move("i3f")))

    first_snapshot = board.history[0]["state"]
    assert first_snapshot["a"].troop_count == 0
    assert first_snapshot["b"].troop_count == 3
    assert first_snapshot["i"].troop_count == 0
    assert first_snapshot["f"].troop_count == 3


def test_history_render_order_is_earliest_first():
    board = Board()
    board.apply_move_pair(MovePair(Move("a3b"), Move("i3f")))
    board.apply_move_pair(MovePair(Move("b3e"), Move("f3c")))

    html = board.to_html_table()
    first_move_idx = html.find("Moves: P1 a3b, P2 i3f")
    second_move_idx = html.find("Moves: P1 b3e, P2 f3c")
    assert first_move_idx != -1
    assert second_move_idx != -1
    assert first_move_idx < second_move_idx


def test_history_starts_with_starting_board_entry():
    board = Board()
    board.apply_move_pair(MovePair(Move("a3b"), Move("i3f")))

    html = board.to_html_table()
    starting_idx = html.find("Starting board")
    move_idx = html.find("Moves: P1 a3b, P2 i3f")
    assert starting_idx != -1
    assert move_idx != -1
    assert starting_idx < move_idx


def test_history_snapshot_is_not_mutated_by_later_moves():
    board = Board()
    board.apply_move_pair(MovePair(Move("a3b"), Move("i3f")))
    first_snapshot = board.history[0]["state"]

    board.apply_move_pair(MovePair(Move("b3e"), Move("f3c")))

    assert first_snapshot["b"].troop_count == 3
    assert first_snapshot["e"].troop_count == 0
    assert first_snapshot["f"].troop_count == 3
    assert first_snapshot["c"].troop_count == 0


def test_equal_collision_records_post_collision_snapshot():
    board = Board()
    _reset_board(board)
    board.state["a"].owner = 1
    board.state["a"].troop_count = 2
    board.state["c"].owner = 2
    board.state["c"].troop_count = 2

    board.apply_move_pair(MovePair(Move("a2b"), Move("c2b")))

    assert board.state["a"].troop_count == 0
    assert board.state["c"].troop_count == 0
    assert board.state["b"].owner == 0
    assert board.state["b"].troop_count == 0

    snapshot = board.history[0]["state"]
    assert snapshot["a"].troop_count == 0
    assert snapshot["c"].troop_count == 0
    assert snapshot["b"].troop_count == 0


def test_swap_unequal_applies_only_residual_troops():
    board = Board()
    _reset_board(board)
    board.state["a"].owner = 1
    board.state["a"].troop_count = 3
    board.state["b"].owner = 2
    board.state["b"].troop_count = 2

    board.apply_move_pair(MovePair(Move("a3b"), Move("b2a")))

    assert board.state["a"].owner == 1
    assert board.state["a"].troop_count == 0
    assert board.state["b"].owner == 1
    assert board.state["b"].troop_count == 1

    move_pair = board.history[0]["move_pair"]
    assert str(move_pair.team_1_move) == "a1b"
    assert str(move_pair.team_2_move) == "b0a"


def test_invalid_origin_move_is_zeroed_and_rendered_in_history():
    board = Board()

    board.apply_move_pair(MovePair(Move("b3e"), Move("i3f")))

    assert board.state["b"].troop_count == 0
    assert board.state["e"].troop_count == 0
    assert board.state["i"].troop_count == 0
    assert board.state["f"].troop_count == 3

    html = board.to_html_table()
    assert "Moves: P1 b0e, P2 i3f" in html


def test_history_html_includes_current_board_plus_each_snapshot_table():
    board = Board()
    board.apply_move_pair(MovePair(Move("a3b"), Move("i3f")))
    board.apply_move_pair(MovePair(Move("b3e"), Move("f3c")))

    html = board.to_html_table()
    assert html.count("<table>") == 4
