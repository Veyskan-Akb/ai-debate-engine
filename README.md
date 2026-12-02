# AI Debate Engine

Two language models argue a topic you choose, with live web search and a
judge scoring every round. Claude takes one side, Gemini the other.

## What it does

- **Two agents, opposing sides.** Claude is Agent A, Gemini is Agent B.
- **Grounded arguments.** Both agents — and the judge — can call Tavily
  for live search results when a claim needs evidence or fact-checking.
- **Round-by-round scoring.** A judge evaluates each round as it happens
  rather than only at the end.
- **Adaptive length.** The debate stops early once rounds stop covering
  new ground, with a floor of 3 rounds and a ceiling of 6.
- **Turn limit.** Each turn is capped at 120 words.
- **Full transcript** saved to a timestamped JSON file.

See [`examples/sample_debate.json`](examples/sample_debate.json) for a
complete run.

## Setup

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

    cp .env.example .env    # then fill in your three API keys

    python debate.py

Requires API keys for Anthropic, Google (Gemini) and Tavily.

## Configuration

Everything tunable sits in a single block at the top of `debate.py`:
round floor and ceiling, the model used for each side, and the per-turn
word limit. Defaults are deliberately cheap models, since a single
debate makes many calls.

## Design decisions

- **One shared search backbone.** Both agents and the judge use the same
  search function. Neither side gets better tooling, so the outcome
  reflects argument quality rather than an asymmetry in access.
- **Per-turn word cap.** Without it, the model that writes longer tends
  to look stronger. Capping turns keeps rounds comparable.
- **Stop on novelty, not on a counter.** The judge decides when the
  debate has run out of new ground; fixed-length debates mostly end in
  repetition.
- **Search failures do not kill the debate.** A failed lookup returns a
  short note into the prompt instead of raising, so one bad network call
  cannot end a run halfway through.
- **Cheap models by default.** Prototyping a multi-round, multi-agent
  loop is expensive; the defaults keep a full debate affordable.
- **Secrets from the environment.** Keys are read with `python-dotenv`,
  so the repository carries no credentials.

## Limitations

- Command-line only; no interface beyond the terminal.
- Exactly two agents with fixed roles.
- The judge sees the same evidence the agents do, so a shared blind spot
  in search results is not caught.
