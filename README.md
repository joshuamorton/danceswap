# Danceswap

Siteswap-inspired state-graph modeling, sequence validation, gap-filling, and Markov loop discovery for partner dance.

## Architecture

- **[`engine.py`](engine.py)** — Style-agnostic graph engine built on NetworkX (`MultiDiGraph`). Loads any dance style from JSON and provides sequence validation, constrained gap-filling (`fill_gap`), PageRank state centrality, and random-walk loop discovery.
- **[`styles/tango.json`](styles/tango.json)** — Declarative Argentine Tango v1 model (`dimensions`, `seed_states`, `moves`, and `when`/`set` `transitions`).
- **[`cli.py`](cli.py)** — CLI playground for inspecting the graph, validating newline-delimited move sequences, bridging gaps between states, and discovering common/rare dance loops.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Graph statistics (states, legal moves, SCCs, diameter)
python3 cli.py stats

# List atomic moves
python3 cli.py moves

# Most central states (PageRank stationary distribution)
python3 cli.py centrality --top 8

# Validate a newline-delimited move sequence (8-count salida básica)
printf "back-walk\nside-left\noutside-right\nforward-walk\ncruzada\nforward-walk\nside-right\ncollect\n" \
  | python3 cli.py validate - --start "left, right, in-line, square"

# Fill the gap between two states (e.g. crossed outside-right -> parallel in-line)
python3 cli.py bridge "left, left, outside-right, square" "left, right, in-line, square" \
  --forbid lead-weight-shift --forbid follow-weight-shift --max 3

# Discover common & rare loops via Markov random walk
python3 cli.py loops --steps 25000 --min-len 3 --max-len 5
```
