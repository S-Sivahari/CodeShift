# Codeshift

Codeshift audits a repository for flaws and migrates it to newer framework versions. Every
change is verified by tests and approved by a person before a pull request opens.

**Status: early development.** There is no runnable end-to-end product yet.

| Part | State |
| --- | --- |
| Run state and reducers (`state.py`) | Done, tested |
| Guardrails: caps, edit policy, schema retry (`guardrails.py`) | Done, tested |
| Pydantic v1 to v2 recipe (`recipes/pydantic_v1_to_v2`) | Codemods done, tested against real v1 and v2 |
| Checkpoint serializer (`checkpoint.py`) | Done, tested; Postgres not connected yet |
| Per-file migrate loop (`graph/migrate_file.py`) | Done, tested with a fake workspace and model |
| Rust core, MCP server, sandbox | Not started |
| Parent graph, batches, review gate, API | Not started |
| Audit mode, trained models, dashboard, evals | Not started |

## Develop

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```sh
cd agents
uv sync
uv run pytest --cov=codeshift_agents
uv run ruff check . ../recipes --config pyproject.toml
uv run mypy codeshift_agents ../recipes/pydantic_v1_to_v2/codemod.py
```

## Design rules

- Codemods rewrite only what is known to behave the same. Everything else is reported with a
  line number and a reason, and goes to the model.
- Models return search-and-replace hunks, never whole files. Each hunk must match exactly once.
- A file leaves the migrate loop either verified or restored to its original content.
- The edit policy runs before anything is written.

## Known limits

- The network-call check sees imports and client construction, not calls on a client object
  that already exists. It covers Python only.
- Codemods do not look through type aliases such as `MaybeInt = Optional[int]`.
