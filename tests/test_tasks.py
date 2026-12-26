import pytest

from scr.tasks import EDIT_TYPES, chat_pieces, first_code, grid, make_case, question_text


@pytest.mark.parametrize("edit_type", EDIT_TYPES)
@pytest.mark.parametrize("position", [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("size", [1, 4, 12])
def test_case_invariants(edit_type, position, size):
    c = make_case(edit_type, position, size, seed=3, n_lines=30)
    assert c.old[: c.start] == c.new[: c.start]
    assert c.old[c.start + c.removed :] == c.new[c.start + c.inserted :]
    assert len(c.new) == len(c.old) - c.removed + c.inserted
    assert len(c.old[c.start + c.removed :]) >= 1  # a suffix always survives
    kinds = [q.kind for q in c.queries]
    assert kinds[-1] == "suffix"
    assert ("edited" in kinds) == (edit_type != "delete")
    current = {f.key: f.code for f in c.new}
    for q in c.queries:
        assert current[q.key] == q.gold
    if edit_type == "update":
        q = c.queries[0]
        assert q.old is not None
        assert q.old != q.gold
    assert len(c.appended) == size


def test_deterministic_and_grid_order():
    assert make_case("insert", 0.5, 4, 1).new == make_case("insert", 0.5, 4, 1).new
    g = grid(seeds=range(2))
    assert len(g) == 90
    assert len({c.case_id for c in g}) == 90
    assert all(
        c.case_id.endswith("-0") for c in g[:45]
    )  # seed 0 first, so partial runs cover all cells


def test_text_helpers():
    assert first_code("The code is 12345.") == "12345"
    assert first_code("no digits") is None
    pre, post = chat_pieces()
    assert "MEMORY FILE" in pre
    assert post.endswith("assistant\n")
    assert "B-100" in question_text("B-100")
    assert make_case("delete", 0.5, 1, 0).appended[0].line().endswith("emptied, no code\n")
