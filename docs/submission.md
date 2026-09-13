# Submission guide: package, validate, freeze, practice

## Package

```
submission/
  submission.json   # game, protocol_version, entrypoint argv, execution cpu|gpu, language
  Dockerfile        # builds the agent image; isolated build worker
  src/              # your code
  weights/          # optional model files
  <lockfile>        # uv.lock / requirements.txt / package-lock.json …
  README.md
  provenance.md     # libraries, pretrained non-language models, attribution
```

`submission.json` example:

```json
{"game": "triad-uno-v1", "protocol_version": "1.0",
 "entrypoint": ["python", "src/agent.py"], "execution": "cpu",
 "language": "python", "models": []}
```

Team ownership comes from your authenticated token, never from the archive.
Upload limit 2 GiB compressed. Unsafe paths (`..`, absolute) are rejected.

## Validation pipeline

`UPLOADED → BUILDING → VALIDATING → VALID` (`BUILD_FAILED` /
`VALIDATION_FAILED` carry downloadable diagnostics):

1. Safe extraction + size checks. 2. Manifest/schema checks. 3. Disposable
build. 4. Handshake. 5. CPU/GPU compat as declared. 6. Decision fixtures.
7. Full games vs baselines (zero fallbacks required). 8. Restart/checkpoint
test. 9. Resource + logging checks.

The resulting image digest is saved; final entries are never rebuilt.

## Versions and deadline freeze

Revise freely during development; designate any VALID version final:

```sh
curl -X POST /api/final -H "Authorization: Bearer $TOKEN" \
  -d '{"version_id": 3}'
```

At the deadline the freeze keeps your designated VALID version, else your
latest VALID version created before the deadline. An in-flight pre-deadline
upload that later passes still qualifies (freeze re-runs after late
validations). After the freeze, uploads are rejected — no replacement code
or weights. A failed new upload never destroys your older VALID version.

## Practice

- Unlimited local sim (`triad-uno play`, `validate-agent --restart-test`).
- Server queue: one outstanding job per team, one 20-game batch per
  30 minutes vs fixed baselines on separate seeds.
- Feedback: wins, draws, placements, latency (mean/p50/max), fallbacks,
  faults. Replays contain only your entitled info; scores never count.

```sh
curl -X POST /api/practice -H "Authorization: Bearer $TOKEN" -d '{"games": 20}'
```
