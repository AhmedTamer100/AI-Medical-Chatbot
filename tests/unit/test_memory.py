"""Memory rules: every unfolded message in the prompt, clipping, fold timing, symptoms."""

from app.domain.session import SessionState, Turn
from app.services import memory


def session_with(messages: list[str]) -> SessionState:
    roles = ["user", "assistant"]
    turns = [Turn(role=roles[i % 2], content=m) for i, m in enumerate(messages)]
    return SessionState(session_id="s", recent_turns=turns)


def test_token_estimate_is_heavier_for_arabic() -> None:
    assert memory.estimate_tokens("a" * 400) == 100
    assert memory.estimate_tokens("ب" * 400) == 160


def test_context_keeps_every_unfolded_message() -> None:
    s = session_with([f"message {i}" for i in range(12)])
    lines = memory.context_turns(s).splitlines()
    assert [line.split(": ", 1)[1] for line in lines] == [f"message {i}" for i in range(12)]


def test_long_messages_are_clipped_not_dropped() -> None:
    answer = "ع" * 1500  # a long Arabic medical reply
    question = "عندي سكر " + "ب" * 290  # a long Arabic question (~120 tokens)
    s = session_with([question if i % 2 == 0 else answer for i in range(12)])
    text = memory.context_turns(s)
    lines = text.splitlines()
    assert len(lines) == 12  # nothing dropped
    assert sum(memory.estimate_tokens(line) for line in lines) <= memory.CONTEXT_TOKENS
    assert all(line == f"user: {question}" for line in lines[::2])  # questions kept whole
    assert max(len(line) for line in lines[1::2]) <= len("assistant: ") + 200  # replies clipped


def test_short_conversations_are_not_clipped() -> None:
    s = session_with(["x" * 380, "y" * 390])
    assert memory.context_turns(s) == f"user: {'x' * 380}\nassistant: {'y' * 390}"


def test_fold_at_twelve_keeps_the_last_four() -> None:
    s = SessionState(session_id="s")
    for i in range(5):
        memory.remember(s, f"q{i}", f"a{i}")
    assert not memory.needs_fold(s) and s.turn_count == 5
    memory.remember(s, "q5", "a5")
    assert memory.needs_fold(s)
    folded = [t.content for t in memory.to_fold(s)]
    assert folded == ["q0", "a0", "q1", "a1", "q2", "a2", "q3", "a3"]
    memory.apply_fold(s, " Patient has a headache. ")
    assert s.summary == "Patient has a headache."
    assert [t.content for t in s.recent_turns] == ["q4", "a4", "q5", "a5"]


def test_every_message_is_in_the_prompt_or_the_summary_input() -> None:
    """Simulate 20 exchanges: before each turn, each earlier message is either still in the
    prompt context or was given to the summarizer at a fold."""
    s = SessionState(session_id="s")
    summarized: set[str] = set()
    for i in range(20):
        visible = memory.context_turns(s)
        for j in range(i):
            for m in (f"q{j}", f"a{j}"):
                assert f": {m}\n" in visible + "\n" or m in summarized, (i, m)
        memory.remember(s, f"q{i}", f"a{i}")
        if memory.needs_fold(s):
            summarized |= {t.content for t in memory.to_fold(s)}
            memory.apply_fold(s, "summary")


def test_stored_turns_are_capped_when_folding_keeps_failing() -> None:
    s = SessionState(session_id="s")
    for i in range(30):
        memory.remember(s, f"q{i}", f"a{i}")
    assert len(s.recent_turns) == memory.MAX_STORED


def test_merge_symptoms_dedupes_and_caps() -> None:
    merged = memory.merge_symptoms(["Headache", "fever"], ["headache", "cough"])
    assert merged == ["fever", "headache", "cough"]
    many = memory.merge_symptoms([f"s{i}" for i in range(10)], [])
    assert many == [f"s{i}" for i in range(2, 10)]


def test_last_replies_are_the_bots_own_words() -> None:
    s = session_with(
        [
            "hi",
            "Hello! How can I help?",
            "cough",
            "[medical answer about: Cough; suggested specialty: Pulmonology] A cough may…",
            "doctors in Cairo",
            "[list_doctors] Pulmonology, Cairo: 1. Dr. Tamer Shawky",
        ]
    )
    assert memory.last_replies(s) == "1. Hello! How can I help?\n2. A cough may…"
    assert memory.last_replies(SessionState(session_id="new")) == "(none)"
