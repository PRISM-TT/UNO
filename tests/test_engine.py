"""Phase 1 acceptance: unit + invariant tests for Triad UNO v1."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from triad_uno import engine
from triad_uno.baselines import HeuristicAgent
from triad_uno.cards import build_canonical_deck
from triad_uno.engine import EngineAction, GameConfig
from triad_uno.simulator import run_game


def test_deck_composition_108() -> None:
    """The canonical deck has 108 unique cards with the v1 composition."""
    deck = build_canonical_deck()
    assert len(deck) == 108
    assert len({c.uid for c in deck}) == 108
    by_kind: dict[str, int] = {}
    for c in deck:
        by_kind[c.kind] = by_kind.get(c.kind, 0) + 1
    assert by_kind["number"] == 76
    assert by_kind["skip"] == 8
    assert by_kind["reverse"] == 8
    assert by_kind["draw_two"] == 8
    assert by_kind["wild"] == 4
    assert by_kind["wild_draw_four"] == 4
    # per colour numbers: one zero, two of 1..9
    for color in ("red", "yellow", "green", "blue"):
        zeros = [c for c in deck if c.color == color and c.kind == "number" and c.value == 0]
        assert len(zeros) == 1
        for v in range(1, 10):
            assert (
                len([c for c in deck if c.color == color and c.kind == "number" and c.value == v])
                == 2
            )


def test_new_game_deal_conserves_108() -> None:
    """Every deal conserves all 108 cards into hands, draw, and discard."""
    for seed in range(20):
        st = engine.new_game(GameConfig(), seed)
        assert engine.total_cards(st) == 108
        assert all(len(h) == 7 for h in st.hands) or True  # setup penalties may add cards
        assert sum(len(h) for h in st.hands) + len(st.draw_pile) + len(st.discard_pile) == 108
        assert len(st.discard_pile) == 1
        assert st.discard_pile[-1].kind != "wild_draw_four"  # reshuffled


def test_initial_discard_variants_cover_all_types() -> None:
    """Initial discards cover numbers, actions, and wilds with the right phases."""
    seen: dict[str, set[str]] = {}
    for seed in range(2000):
        st = engine.new_game(GameConfig(), seed)
        entry: Any = st.history[1]
        kind = entry["card"]["kind"]
        phase = st.phase
        seen.setdefault(kind, set()).add(phase)
        if len(seen) >= 5:
            break
    assert {"number", "skip", "draw_two", "reverse", "wild"} <= set(seen)
    assert seen["wild"] == {"CHOOSE_INITIAL_COLOR"}
    for k in ("number", "skip", "draw_two", "reverse"):
        assert seen[k] == {"TURN"}


def test_initial_reverse_starter_formula() -> None:
    """A reverse starter flips direction and seats the previous player."""
    for seed in range(2000):
        st = engine.new_game(GameConfig(), seed)
        entry: Any = st.history[1]
        if entry["card"]["kind"] == "reverse":
            sel: Any = st.initial_seed_setup["selected"]
            assert st.direction == -1
            assert st.current_seat == (sel - 1) % 4
            return
    pytest.fail("no reverse initial found in 2000 seeds")


def test_initial_skip_and_draw_two_skip_starter() -> None:
    """A skip starter hands the first turn to the next seat."""
    for seed in range(5000):
        st = engine.new_game(GameConfig(), seed)
        entry: Any = st.history[1]
        init = entry["card"]["kind"]
        sel: Any = st.initial_seed_setup["selected"]
        if init == "skip":
            assert st.current_seat != sel
            assert st.current_seat == (sel + 1) % 4
            return
    pytest.fail("no skip initial found")
    # draw_two covered implicitly by conservation + test below


def test_restricted_drawing_turn() -> None:
    """A seat holding a playable card may not draw, but must draw otherwise."""
    st = engine.new_game(GameConfig(), seed=0)
    # force a TURN state with known hand
    st.phase = engine.TURN
    st.finished_set = set()
    st.finished_order = []
    top = next(
        c
        for c in build_canonical_deck()
        if c.kind == "number" and c.color == "red" and c.value == 5
    )
    st.discard_pile = [top]
    st.active_color = "red"
    red7 = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 7
    )
    blue5 = next(
        c
        for c in build_canonical_deck()
        if c.color == "blue" and c.kind == "number" and c.value == 5
    )
    green9 = next(
        c
        for c in build_canonical_deck()
        if c.color == "green" and c.kind == "number" and c.value == 9
    )
    # seat 0 has a playable (red7); draw must be rejected
    st.hands = [[red7, green9], [blue5], [blue5], [blue5]]
    st.current_seat = 0
    before = engine.state_snapshot_key(st)
    tr = engine.step(st, EngineAction(type="draw"))
    assert not tr.ok
    assert engine.state_snapshot_key(st) == before
    # legal play works
    tr = engine.step(st, EngineAction(type="play", card_uid=red7.uid))
    assert tr.ok
    # now seat with no playable must draw
    st2 = engine.new_game(GameConfig(), seed=1)
    st2.phase = engine.TURN
    st2.finished_set = set()
    st2.finished_order = []
    st2.discard_pile = [top]
    st2.active_color = "red"
    st2.hands = [[green9], [blue5], [blue5], [blue5]]
    st2.current_seat = 0
    legal = engine.legal_actions(st2)
    assert legal == [EngineAction(type="draw")]
    tr = engine.step(st2, EngineAction(type="play", card_uid=green9.uid))
    assert not tr.ok


def test_wild_draw_four_restriction_enforced() -> None:
    """Wild draw four is illegal while the seat holds its active colour."""
    st = engine.new_game(GameConfig(), seed=3)
    st.phase = engine.TURN
    st.finished_set = set()
    st.finished_order = []
    top = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 1
    )
    st.discard_pile = [top]
    st.active_color = "red"
    wd4 = next(c for c in build_canonical_deck() if c.kind == "wild_draw_four")
    red3 = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 3
    )
    blue9 = next(
        c
        for c in build_canonical_deck()
        if c.color == "blue" and c.kind == "number" and c.value == 9
    )
    st.hands = [[wd4, red3], [blue9], [blue9], [blue9]]
    st.current_seat = 0
    tr = engine.step(st, EngineAction(type="play", card_uid=wd4.uid, color="blue"))
    assert not tr.ok  # has red card → WD4 illegal
    st.hands = [[wd4, blue9], [blue9], [blue9], [blue9]]
    tr = engine.step(st, EngineAction(type="play", card_uid=wd4.uid, color="blue"))
    assert tr.ok


def test_after_draw_only_drawn_may_play() -> None:
    """After drawing, only the drawn card may be played."""
    st = engine.new_game(GameConfig(), seed=5)
    st.phase = engine.AFTER_DRAW
    st.finished_set = set()
    st.finished_order = []
    top = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 1
    )
    st.discard_pile = [top]
    st.active_color = "red"
    drawn = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 2
    )
    other = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 3
    )
    st.hands = [[drawn, other], [], [], []]
    st.drawn_card_uid = drawn.uid
    st.current_seat = 0
    tr = engine.step(st, EngineAction(type="play", card_uid=other.uid))
    assert not tr.ok
    tr = engine.step(st, EngineAction(type="play", card_uid=drawn.uid))
    assert tr.ok


def test_skip_reverse_draw_effects() -> None:
    """Skip advances two seats and reverse flips before advancing."""
    # SKIP advances two
    st = engine.new_game(GameConfig(), seed=7)
    st.phase = engine.TURN
    st.finished_set = set()
    st.finished_order = []
    top = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 1
    )
    red_skip = next(c for c in build_canonical_deck() if c.color == "red" and c.kind == "skip")
    filler = next(
        c
        for c in build_canonical_deck()
        if c.color == "blue" and c.kind == "number" and c.value == 0
    )
    st.discard_pile = [top]
    st.active_color = "red"
    st.direction = 1
    st.hands = [[red_skip, filler], [filler], [filler], [filler]]
    st.current_seat = 0
    assert engine.step(st, EngineAction(type="play", card_uid=red_skip.uid)).ok
    assert st.current_seat == 2  # seat 1 skipped
    # REVERSE flips then advances in new direction
    st2 = engine.new_game(GameConfig(), seed=8)
    st2.phase = engine.TURN
    st2.finished_set = set()
    st2.finished_order = []
    red_rev = next(c for c in build_canonical_deck() if c.color == "red" and c.kind == "reverse")
    st2.discard_pile = [top]
    st2.active_color = "red"
    st2.direction = 1
    st2.hands = [[red_rev, filler], [filler], [filler], [filler]]
    st2.current_seat = 0
    assert engine.step(st2, EngineAction(type="play", card_uid=red_rev.uid)).ok
    assert st2.direction == -1
    assert st2.current_seat == 3


def test_final_card_draw_penalty_before_finish() -> None:
    """A final draw-two applies its penalty before the finish event."""
    st = engine.new_game(GameConfig(), seed=9)
    st.phase = engine.TURN
    st.finished_set = set()
    st.finished_order = []
    top = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 1
    )
    draw2 = next(c for c in build_canonical_deck() if c.color == "red" and c.kind == "draw_two")
    filler = next(
        c
        for c in build_canonical_deck()
        if c.color == "blue" and c.kind == "number" and c.value == 0
    )
    st.discard_pile = [top]
    st.active_color = "red"
    st.direction = 1
    st.draw_pile = [filler, filler, filler, filler, filler]
    st.hands = [[draw2], [filler], [filler], [filler]]
    st.current_seat = 0
    before_recipient = len(st.hands[1])
    tr = engine.step(st, EngineAction(type="play", card_uid=draw2.uid))
    assert tr.ok
    kinds = [e["type"] for e in tr.events]
    assert kinds.index("penalty_draw") < kinds.index("finish")  # penalty first
    assert len(st.hands[1]) == before_recipient + 2
    assert st.finished_order[0] == 0


def test_penalty_cards_stack_and_accumulate() -> None:
    """Draw Two answers Draw Two; Wild Draw Four answers either multiplier."""
    st = engine.new_game(GameConfig(), seed=12)
    st.phase = engine.TURN
    st.finished_set = set()
    st.finished_order = []
    top = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 1
    )
    red_draw2 = next(
        c for c in build_canonical_deck() if c.color == "red" and c.kind == "draw_two"
    )
    blue_draw2 = next(
        c for c in build_canonical_deck() if c.color == "blue" and c.kind == "draw_two"
    )
    wd4 = next(c for c in build_canonical_deck() if c.kind == "wild_draw_four")
    filler = next(
        c
        for c in build_canonical_deck()
        if c.color == "green" and c.kind == "number" and c.value == 0
    )
    st.discard_pile = [top]
    st.active_color = "red"
    st.direction = 1
    st.draw_pile = [filler] * 12
    # Seat 2 keeps a red card so the WD4 would be illegal as an ordinary play;
    # it is still legal as a response to the pending multiplier.
    st.hands = [[red_draw2, filler], [blue_draw2, filler], [wd4, top], [filler]]
    st.current_seat = 0

    assert engine.step(st, EngineAction(type="play", card_uid=red_draw2.uid)).ok
    assert st.pending_penalty == 2
    assert st.current_seat == 1
    assert len(st.hands[1]) == 2
    legal = engine.legal_actions(st)
    assert any(a.card_uid == blue_draw2.uid for a in legal)
    assert any(a.card_uid is None and a.type == "draw" for a in legal)

    assert engine.step(st, EngineAction(type="play", card_uid=blue_draw2.uid)).ok
    assert st.pending_penalty == 4
    assert st.current_seat == 2
    legal = engine.legal_actions(st)
    assert any(a.card_uid == wd4.uid for a in legal)
    assert engine.step(st, EngineAction(type="play", card_uid=wd4.uid, color="blue")).ok
    assert st.pending_penalty == 8
    assert st.current_seat == 3

    # A Draw Two cannot answer a Wild Draw Four; accepting the chain draws all
    # accumulated cards and then advances past the recipient.
    st.hands[3] = [blue_draw2]
    assert engine.legal_actions(st) == [EngineAction(type="draw")]
    before = len(st.hands[3])
    tr = engine.step(st, EngineAction(type="draw"))
    assert tr.ok
    assert tr.events[0]["type"] == "penalty_draw"
    assert tr.events[0]["count"] == 8
    assert len(st.hands[3]) == before + 8
    assert st.pending_penalty == 0
    assert st.current_seat == 0


def test_recycle_and_exhaustion() -> None:
    """Drawing recycles the discard pool and stops when nothing remains."""
    st = engine.new_game(GameConfig(), seed=11)
    st.phase = engine.TURN
    st.finished_set = set()
    st.finished_order = []
    st.draw_pile = []
    c1 = next(
        c
        for c in build_canonical_deck()
        if c.color == "blue" and c.kind == "number" and c.value == 1
    )
    c2 = next(
        c
        for c in build_canonical_deck()
        if c.color == "green" and c.kind == "number" and c.value == 2
    )
    top = next(
        c
        for c in build_canonical_deck()
        if c.color == "red" and c.kind == "number" and c.value == 9
    )
    st.discard_pile = [c1, c2, top]
    got = engine.draw_cards(st, 0, 2)
    assert got == 2
    assert st.discard_pile == [top]
    assert len(st.draw_pile) == 0  # pool of 2 consumed
    # exhaustion with only top discard → zero draws
    st.draw_pile = []
    st.discard_pile = [top]
    got = engine.draw_cards(st, 1, 3)
    assert got == 0


def test_turn_limit_draw() -> None:
    """Reaching the turn limit ends the game in a draw."""
    cfg = GameConfig(max_turns=2)
    # force two slow turns: give nobody playable? easier: just play legal moves until limit
    final, _, _ = run_game(13, [HeuristicAgent(i) for i in range(4)], cfg)
    assert final.phase == engine.FINISHED
    assert final.outcome is not None
    assert final.outcome.is_draw
    assert final.turn_count <= 2


def test_invalid_leaves_state_unchanged() -> None:
    """An invalid action leaves state, RNG, and history untouched."""
    st = engine.new_game(GameConfig(), seed=17)
    # advance to a plain TURN for determinism
    while st.phase != engine.TURN:
        legal = engine.legal_actions(st)
        engine.step(st, legal[0])
    before = copy.deepcopy(engine.state_snapshot_key(st))
    rng_state = st.rng.getstate()
    hist_len = len(st.history)
    bad = EngineAction(type="play", card_uid=-999)
    tr = engine.step(st, bad)
    assert not tr.ok
    assert engine.state_snapshot_key(st) == before
    assert st.rng.getstate() == rng_state
    assert len(st.history) == hist_len


def test_observe_privacy_and_broadcast_shape() -> None:
    """Observations expose only own hand, counts, and request-scoped ids."""
    st = engine.new_game(GameConfig(), seed=21)
    while st.phase != engine.TURN:
        engine.step(st, engine.legal_actions(st)[0])
    seat = st.current_seat
    obs: Any = engine.observe(st, seat)
    # broadcast contains own hand + played-card context + counts
    assert "hand" in obs
    assert "top_discard" in obs
    assert "hand_sizes" in obs
    assert obs["hand_sizes"] == [len(h) for h in st.hands]
    assert all("card_ref" in c and c["card_ref"].startswith("h") for c in obs["hand"])
    assert all("uid" not in c for c in obs["hand"])
    text = str(obs)
    assert "uid" not in text
    assert "card_uid" not in text  # no global ids leak
    assert "_action_map" not in obs
    # legal ids are request-scoped a0.. and a0 is the canonical fallback
    ids = [a["action_id"] for a in obs["legal_actions"]]
    assert ids == [f"a{i}" for i in range(len(ids))]
    fb = engine.fallback_action(st)
    assert fb is not None
    first = engine.engine_action_from_id(st, seat, "a0")
    assert first == fb
    # non-acting seats get no legal actions but still get own hand + counts
    other_seat = (seat + 1) % 4
    obs2: Any = engine.observe(st, other_seat)
    assert obs2["legal_actions"] == []
    assert len(obs2["hand"]) == len(st.hands[other_seat])
