import pytest

from allsfair.exceptions import ImproperlyFormattedMove, InvalidMove
from allsfair.models import Board, Move, MovePair


def _reset_board(board: Board):
    for node in board.state.values():
        node.owner = 0
        node.troop_count = 0


def test_move_raises_on_invalid_adjacency():
    with pytest.raises(InvalidMove):
        Move("a1c")


def test_move_raises_on_improper_format():
    with pytest.raises(ImproperlyFormattedMove):
        Move("a-b")


def test_move_pair_string_representation():
    move_pair = MovePair(Move("a1b"), Move("i1h"))
    assert str(move_pair) == "a1b + i1h"


def test_board_string_representation_contains_grid_rows():
    board = Board()

    rendered = str(board)
    assert "| a: 1 3 " in rendered
    assert "| i: 2 3 " in rendered
    assert rendered.count("\n") == 3


def test_to_html_table_includes_winner_banner_for_team_1():
    board = Board()
    _reset_board(board)
    board.state["i"].owner = 1
    board.state["i"].troop_count = 1
    board.state["a"].owner = 1
    board.state["a"].troop_count = 1

    html = board.to_html_table()
    assert "Winner is team <span class='player1'>1</span>" in html


def test_move_is_clamped_to_available_troops():
    board = Board()
    move = Move("a9b")

    assert board._is_move_possible(move, 1) is True
    assert move.troop_count == 3


def test_apply_move_pair_zeroes_team_2_move_if_origin_not_owned():
    board = Board()
    board.state["i"].owner = 1

    board.apply_move_pair(MovePair(Move("a1b"), Move("i1h")))

    latest = board.history[0]["move_pair"]
    assert latest.team_2_move.troop_count == 0


def test_swap_with_team_2_larger_leaves_team_2_residual():
    board = Board()
    _reset_board(board)
    board.state["a"].owner = 1
    board.state["a"].troop_count = 2
    board.state["b"].owner = 2
    board.state["b"].troop_count = 3

    board.apply_move_pair(MovePair(Move("a2b"), Move("b3a")))

    assert board.state["a"].owner == 2
    assert board.state["a"].troop_count == 1
    assert board.state["b"].owner == 2
    assert board.state["b"].troop_count == 0


def test_winner_returns_team_2_when_team_1_base_taken_and_no_team_1_troops():
    board = Board()
    _reset_board(board)
    board.state["a"].owner = 2
    board.state["a"].troop_count = 1
    board.state["i"].owner = 2
    board.state["i"].troop_count = 1

    assert board.winner == 2


def test_restock_returns_early_when_winner_exists(capsys):
    board = Board()
    _reset_board(board)
    board.state["i"].owner = 1
    board.state["i"].troop_count = 1
    board.state["a"].owner = 1
    board.state["a"].troop_count = 1

    board.restock()
    output = capsys.readouterr().out

    assert output.strip() == "Winner is 1"
    assert board.state["a"].troop_count == 1
