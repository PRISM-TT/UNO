"""Documentation examples run in CI: quickstart snippet + training snippets."""

from __future__ import annotations

import re
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


def extract_python_blocks(doc: str, marker: str) -> list[str]:
    text = (DOCS_DIR / doc).read_text()
    pattern = re.compile(re.escape(marker) + r"\s*```python\s*(.*?)```", re.DOTALL)
    return [m.group(1) for m in pattern.finditer(text)]


def test_quickstart_agent_snippet_selects_legal_action():
    from triad_uno import engine
    from triad_uno.engine import GameConfig
    blocks = extract_python_blocks("quickstart.md", "<!-- test: exec-select -->")
    assert len(blocks) == 1
    namespace: dict = {}
    exec(compile(blocks[0], "quickstart.md", "exec"), namespace)  # noqa: S102 — testing doc example
    agent_cls = namespace["MyAgent"]
    st = engine.new_game(GameConfig(), 6)
    while st.phase != engine.TURN:
        engine.step(st, engine.legal_actions(st)[0])
    obs = engine.observe(st, st.current_seat)
    aid, new_state = agent_cls().select_action(obs, None)
    assert aid in {a["action_id"] for a in obs["legal_actions"]}
    assert new_state is None


def test_training_snippets_run():
    text = (DOCS_DIR / "training.md").read_text()
    bodies = re.findall(r"```python\s*(.*?)```", text, re.DOTALL)
    assert bodies, "training.md must contain runnable python examples"
    for body in bodies:
        namespace: dict = {}
        exec(compile(body, "training.md", "exec"), namespace)  # noqa: S102 — testing doc example
