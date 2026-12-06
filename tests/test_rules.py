import pytest

from draftcast.domain.rules import (DRAFT_LENGTH, DRAFT_SEQUENCE, ActionType, Drafter, DraftRuleError, DraftState,
                                    SeriesState)

CHAMPS = [f"C{i}" for i in range(60)]


def play_full(draft: DraftState, champs: list[str]) -> DraftState:
    it = iter(champs)
    while not draft.is_complete:
        team, act = draft.next_turn()
        champ = next(c for c in it if draft.is_legal(c))
        draft = draft.apply(champ, draft.open_roles(team)[0] if act is ActionType.PICK else None)
    return draft


def test_sequence_matches_tournament_draft():
    assert DRAFT_LENGTH == 20
    acts = "".join("B" if a is ActionType.BAN else "P" for _, a in DRAFT_SEQUENCE)
    assert acts == "BBBBBB" "PPPPPP" "BBBB" "PPPP"
    who = "".join("F" if d is Drafter.FIRST else "S" for d, _ in DRAFT_SEQUENCE)
    assert who == "FSFSFS" "FSSFFS" "SFSF" "SFFS"


def test_first_pick_is_independent_of_side():
    d = DraftState(first_pick_team=1, blue_team=0)
    assert d.next_turn() == (1, ActionType.BAN)
    assert d.side_of(0) == "blue" and d.side_of(1) == "red"


def test_each_team_gets_five_bans_and_five_picks_with_unique_roles():
    d = play_full(DraftState(first_pick_team=0, blue_team=0), CHAMPS)
    for t in (0, 1):
        assert len(d.bans(t)) == 5 and len(d.picks(t)) == 5
        assert sorted(a.role for a in d.picks(t)) == sorted(["TOP", "JNG", "MID", "BOT", "SUP"])
    with pytest.raises(DraftRuleError):
        d.apply("C59")


def test_no_duplicates_and_pick_needs_open_role():
    d = DraftState(first_pick_team=0, blue_team=0).apply("C0")
    with pytest.raises(DraftRuleError):
        d.apply("C0")
    d = play_full(d, CHAMPS[1:])  # still legal sequence
    assert d.is_complete
    d2 = DraftState(0, 0)
    for c in CHAMPS[:6]:
        d2 = d2.apply(c)
    with pytest.raises(DraftRuleError):
        d2.apply("C10")             # pick without role
    d2 = d2.apply("C10", "MID")
    d2 = d2.apply("C11", "MID")     # other team may use MID
    with pytest.raises(DraftRuleError):
        d2.apply("C12", "MID").apply("C13", "MID")  # team B already has MID


def test_fearless_locks_picks_not_bans_across_series():
    s = SeriesState("Bo3")
    g1 = play_full(s.new_game(0, 0), CHAMPS)
    s.record(g1, winner=0)
    picked = {a.champion for a in g1.actions if a.action is ActionType.PICK}
    banned = {a.champion for a in g1.actions if a.action is ActionType.BAN}
    g2 = s.new_game(1, 1)
    assert g2.locked == picked
    assert not (g2.locked & banned)
    with pytest.raises(DraftRuleError):
        g2.apply(next(iter(picked)))
    g2.apply(next(iter(banned)))  # bans can be banned/picked again


def test_series_ends_when_decided():
    s = SeriesState("Bo3")
    for _ in range(2):
        s.record(play_full(s.new_game(0, 0), [c for c in CHAMPS if c not in s.fearless_locked()]), winner=1)
    assert s.is_over and s.score() == (0, 2)
    with pytest.raises(DraftRuleError):
        s.new_game(0, 0)


def test_undo():
    d = DraftState(0, 0).apply("C1").apply("C2")
    assert d.undo().step == 1 and d.undo().undo().undo().step == 0
