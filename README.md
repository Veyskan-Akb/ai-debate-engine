# AI Debate Engine

Two language models argue a topic you choose, with live web search and a
judge scoring every round. Claude takes one side, Gemini the other, and
the final verdict is fact-checked before it is written.

## What it does

- **Two agents, opposing sides.** You enter a topic and each side's
  position; Claude argues as Agent A, Gemini as Agent B.
- **Grounded arguments.** Before each turn, a cheap model call decides
  whether a web search would strengthen the argument and what to search
  for. If so, Tavily results are injected into that turn's prompt.
- **Round-by-round scoring.** A judge scores both sides out of 10 after
  every round and reports a running total.
- **Adaptive length.** The judge also reports whether the round covered
  new ground. Once it stops, the debate ends — with a floor of 3 rounds
  and a ceiling of 6.
- **Fact-checked verdict.** Before the final judgment, the system
  extracts up to three checkable claims from the transcript, searches
  each one, and feeds the results into the verdict.
- **Full transcript** saved to timestamped JSON: topic, stances,
  every turn, the per-round score log, and the final verdict.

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

Everything tunable sits in one block at the top of `debate.py`: the
round floor and ceiling, the model for each side, and the per-turn word
limit. Defaults are deliberately cheap models, since one debate makes
many calls.

## Design decisions

- **Both agents share one search backbone.** The same function decides
  whether to search and runs the query, regardless of which model is
  speaking. Neither side gets better tooling, so the outcome reflects
  argument quality rather than an asymmetry in access.
- **Per-turn word cap.** Without a cap, the model that writes longer
  tends to look stronger. Capping turns keeps rounds comparable.
- **Stop on novelty, not on a counter.** The judge decides when the
  debate has run out of new ground. Fixed-length debates mostly end in
  repetition.
- **The judge must return JSON, and sometimes won't.** Models wrap JSON
  in prose or code fences despite instructions, so the response is
  stripped of fences and parsed defensively; on failure the round scores
  neutral and the debate continues rather than crashing.
- **Search failures degrade instead of raising.** A failed lookup
  returns a short note into the prompt, so one bad network call cannot
  end a run halfway through.
- **Each agent sees the transcript from its own side.** Turns are
  relabeled "You" and "Your opponent" rather than A and B, so neither
  model has to track which letter it is.
- **Cheap models by default.** Prototyping a multi-round, multi-agent
  loop with a judge gets expensive quickly.
- **Secrets from the environment.** Keys are read with `python-dotenv`,
  so the repository carries no credentials.

## Limitations

- **The judge is Claude, and so is Agent A.** Whether this produces a
  measurable self-preference is untested — an obvious next step is to
  run the same debates with the judge swapped and compare verdicts.
- **The system prompt reaches the two models differently.** Claude
  receives it through the API's dedicated system parameter; Gemini gets
  it prepended to the user prompt. The instructions are identical but
  the delivery is not, which may itself affect behavior.
- The judge searches the same source the agents do, so a shared blind
  spot in results is not caught.
- Command-line only, two agents, fixed roles.
