from allsfair.models import Board, Move, MovePair


def test_game_flow():
    board = Board()

    assert board.state["a"].owner == 1
    assert board.state["a"].troop_count == 3
    assert board.state["i"].owner == 2
    assert board.state["i"].troop_count == 3

    board.apply_move_pair(MovePair(Move("a3b"), Move("i3f")))
    assert board.state["a"].owner == 1
    assert board.state["a"].troop_count == 0
    assert board.state["b"].owner == 1
    assert board.state["b"].troop_count == 3
    assert board.state["f"].owner == 2
    assert board.state["f"].troop_count == 3
    assert board.state["i"].owner == 2
    assert board.state["i"].troop_count == 0

    board.apply_move_pair(MovePair(Move("b3e"), Move("f3c")))
    assert board.state["b"].owner == 1
    assert board.state["b"].troop_count == 0
    assert board.state["e"].owner == 1
    assert board.state["e"].troop_count == 3
    assert board.state["c"].owner == 2
    assert board.state["c"].troop_count == 3
    assert board.state["f"].owner == 2
    assert board.state["f"].troop_count == 0

    board.apply_move_pair(MovePair(Move("e3h"), Move("c3b")))
    assert board.state["e"].owner == 1
    assert board.state["e"].troop_count == 0
    assert board.state["h"].owner == 1
    assert board.state["h"].troop_count == 3
    assert board.state["c"].owner == 2
    assert board.state["c"].troop_count == 0
    assert board.state["b"].owner == 2
    assert board.state["b"].troop_count == 3

    board.restock()

    assert board.state["a"].troop_count == 3  # 0 + 3 restock
    assert board.state["i"].troop_count == 4  # 0 + 4 restock

    # No winner yet — both still have troops and home squares
    assert board.winner == 0
