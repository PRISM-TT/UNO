# Triad Tactics — UNO platform (Triad UNO v1)

Complete event platform: deterministic engine, participant SDK + protocol,
four-agent execution, submission portal, practice queue, scheduled
evaluation with standings and replays, organizer controls, runbook.

- Engine + SDK + runner + match worker: `src/triad_uno/`
- Wire contract: `src/triad_uno/schemas/*.json` (protocol v1.0)
- Ruleset: `docs/ruleset.md`
- Participants: `docs/quickstart.md`, `docs/protocol.md`, `docs/training.md`,
  `docs/submission.md`
- Execution + isolation + GPU: `docs/match_worker.md`
- Evaluation + scoring + operations: `docs/evaluation.md`, `docs/runbook.md`
- Example agents: `examples/` (Python CPU, GPU-optional, stateful, Node)
- Run tests: `uv run pytest`
- Quick sim: `uv run triad-uno play --seed 1 --games 5`
- Validate an agent: `uv run triad-uno validate-agent --cmd "uv run python examples/python_heuristic/agent.py" --games 3 --restart-test`
- Four-agent match: `uv run triad-uno match --cmd "uv run python examples/python_heuristic/agent.py" --seats 0,1,2,3 --games 1`
- GPU probe: `uv run triad-uno gpu-report`
- Portal: `uv run triad-uno server --db data/triad.db --artifacts data/artifacts`
- Worker: `uv run triad-uno worker --db data/triad.db --artifacts data/artifacts --worker-id w1`
- Schedule audit: `uv run triad-uno schedule --teams a,b,c,d,e,f,g,h --appearances 4 --seed 7`
- Standings: `uv run triad-uno standings --db data/triad.db --eval-id final`
