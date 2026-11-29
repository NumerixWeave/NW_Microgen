# Contributing

## Local setup

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
```

Run the example smoke suite before submitting changes:

```bash
./scripts/smoke_examples.sh
```

## Design constraints

- Geometry samplers are the source of truth. Voxel and mesh backends must call
  the same samplers rather than duplicate material-assignment logic.
- Physical material IDs, ply IDs, geometric roles, and tow-instance IDs remain
  separate fields.
- New domain maps must provide forward placement, inverse routing, local bases,
  and a positive-Jacobian structured mapping.
- Every bug fix requires a focused regression test. Geometry has enough ways to
  embarrass everyone without inviting repeat performances.

## Release checks

```bash
uv sync --extra dev
uv lock --check
uv run ruff check .
uv run pytest --cov=nw_microgen
uv build
```
