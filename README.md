# Allsfair

A fair game of simultaneous, predetermined moves.

## Local CLI demo

To test the game locally, run:

```bash
python play_cli.py
```

Options:

- `--max-rounds 100` cap rounds before stopping.
- `--show-input` show move text while typing (default hides typed moves).

Move format is `{from}{troops}{to}` such as `a3b`.
Each round: both players enter 3 moves first, then the 3 move pairs resolve one-by-one.

