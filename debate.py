"""
AI Debate Engine — Phase 2
Two LLMs (Claude as Agent A, Gemini as Agent B) debate a topic you choose.
Both agents (and the final judge) can pull in real search results via
Tavily when it would meaningfully strengthen an argument or fact-check a
claim. A judge scores every round live, and the debate stops early once
no new ground is being covered (or hits a hard round ceiling).
"""
import os
import json
from datetime import datetime

import anthropic
from google import genai as google_genai
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv() # reads the .env file in this folder and loads it into os.environ

# ---------------------------------------------------------------------------
# CONFIG — edit these to change the debate
# ---------------------------------------------------------------------------

MIN_ROUNDS = 3   # debate will never stop before this many rounds
MAX_ROUNDS = 6   # hard ceiling, regardless of judge decision

CLAUDE_MODEL = "claude-haiku-4-5-20251001"   # cheap, good enough to prototype with
GEMINI_MODEL = "gemini-3.1-flash-lite"           # cheap/free tier

MAX_WORDS_PER_TURN = 120

# ---------------------------------------------------------------------------
# CLIENTS
# ---------------------------------------------------------------------------

claude_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
gemini_client = google_genai.Client(api_key=os.environ["GEMINI_API_KEY"])
tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

# ---------------------------------------------------------------------------
# SEARCH — single shared backbone used by both agents and the judge
# ---------------------------------------------------------------------------

def tavily_search(query: str) -> str:
    """Runs a Tavily search and returns a short plain-text summary of the
    top results, formatted for dropping straight into a prompt."""
    try:
        results = tavily_client.search(query, max_results=3)
        entries = results.get("results", [])
        if not entries:
            return "(no results found)"
        lines = []
        for entry in entries:
            title = entry.get("title", "untitled")
            content = entry.get("content", "")[:300]
            lines.append(f"- {title}: {content}")
        return "\n".join(lines)
    except Exception as e:
        return f"(search failed: {e})"

def decide_search_query(transcript, speaking_as:str, topic:str, stance:str):
    """Cheap Claude call: does this next turn need a search, and if so, what
    should we search for? Shared logic for both Agent A and Agent B so they
    get identical search behavior regardless of which model is speaking."""

    prompt_context = format_transcript_for_prompt(transcript, speaking_as=speaking_as)
    decision_prompt = (
        f"A debater (arguing: {stance}) on the topic '{topic}' is about to take their "
        f"next turn. Debate so far:\n\n{prompt_context}\n\n"
        f"Would a web search meaningfully strengthen their next argument (a recent event, "
        f"statistic, or verifiable example)? If yes, respond with ONLY a short search query "
        f"(a few words, no explanation). If no search is needed, respond with exactly: "
        f"NO_SEARCH_NEEDED"
    )

    response = claude_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=50,
        messages=[{"role": "user", "content": decision_prompt}],
    )

    result = response.content[0].text.strip()
    if "NO_SEARCH_NEEDED" in result:
        return None
    return result

def maybe_search(transcript, speaking_as:str , topic:str, stance:str):
    """Combines the decision + search step. Returns a search-findings block
    ready to drop into a prompt, or an empty string if no search was needed."""

    query = decide_search_query(transcript, speaking_as, topic, stance)

    if not query:
        return ""

    findings = tavily_search(query)
    return f"[Search: \"{query}\"]\n{findings}"

# ---------------------------------------------------------------------------
# SETUP — ask the user for topic and stances
# ---------------------------------------------------------------------------

def get_debate_setup():
    print("=== SET UP YOUR DEBATE ===\n")
 
    topic = input("Topic (Enter for default): ").strip()
    if not topic:
        topic = "AI models should be open-sourced by default"
 
    stance_a = input("Agent A's position (Enter for default 'FOR'): ").strip()
    if not stance_a:
        stance_a = f"FOR the motion: {topic}"
 
    stance_b = input("Agent B's position (Enter for default 'AGAINST'): ").strip()
    if not stance_b:
        stance_b = f"AGAINST the motion: {topic}"
 
    print()
    return topic, stance_a, stance_b
    

# ---------------------------------------------------------------------------
# PROMPT BUILDING
# ---------------------------------------------------------------------------

def build_system_prompt(topic:str, stance:str) -> str:
    return (
        f"You are a skilled debater. Topic: '{topic}'.\n"
        f"Your position: {stance}.\n"
        f"Rules:\n"
        f"- Stay under {MAX_WORDS_PER_TURN} words per turn.\n"
        f"- Every turn must directly rebut your opponent's last point before making a new one "
        f"(except your very first turn, which just opens your case).\n"
        f"- Be persuasive and concrete. Use examples, not vague generalities.\n"
        f"If search findings are provided to you in the prompt, feel free to draw on them "
        f"to ground your argument in something specific and real.\n"
        f"- Do not use markdown formatting (no headers, no bold, no bullet points) — write in "
        "plain prose only, like natural spoken debate.\n"
        f"- Never break character or acknowledge you are an AI."
    )

def format_transcript_for_prompt(transcript, speaking_as: str) -> str:
    """Turns the transcript so far into a plain-text block for the next model call."""
    if not transcript:
        return "This is the opening round. Make your opening argument."

    lines = []
    for turn in transcript:
        label = "You" if turn["speaker"]==speaking_as else "Your opponent"
        lines.append(f"{label}: {turn['text']}")
    return "\n\n".join(lines) + "\n\nNow respond with your next turn."


# ---------------------------------------------------------------------------
# MODEL CALLS
# ---------------------------------------------------------------------------

def call_claude(transcript, topic, stance) -> str:
    prompt = format_transcript_for_prompt(transcript, speaking_as="A")
    search_context = maybe_search(transcript, "A", topic, stance)
    user_content = prompt
    if search_context:
        user_content = f"{search_context}\n\n{prompt}"

    response = claude_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=600,
        system=build_system_prompt(topic, stance),
        messages=[{"role": "user", "content": user_content}],
    )

    return response.content[0].text.strip()

def call_gemini(transcript, topic, stance) -> str:
    prompt = format_transcript_for_prompt(transcript, speaking_as="B")
    search_context = maybe_search(transcript, "B", topic, stance)
    full_prompt = build_system_prompt(topic, stance) + "\n\n"

    if search_context:
        full_prompt += f"{search_context}\n\n"
    full_prompt += prompt

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=full_prompt,
    )
    return response.text.strip()

def call_round_judge(transcript, topic, round_num) -> dict:
    """Scores the most recent round and decides if the debate has gone stale.
    Returns a dict; falls back to safe defaults if the model doesn't return
    valid JSON (LLMs occasionally wrap JSON in prose despite instructions)."""

    full_debate = "\n\n".join(
         f"[{t['speaker']}]: {t['text']}" for t in transcript
    )

    judge_prompt = (
        f"You are scoring round {round_num} of a live debate. Topic: '{topic}'.\n\n"
        f"Full transcript so far:\n\n{full_debate}\n\n"
        f"Score ONLY round {round_num} (the most recent exchange) below...\n"
        f"Respond with ONLY valid JSON, no other text, in this exact shape:\n"
        f'{{"a_score": <1-10 int, this round only>, '
        f'"b_score": <1-10 int, this round only>, '
        f'"repeating": <true/false, are both sides mostly restating earlier points '
        f'with no new ground>}}'
    )
    response = claude_client.messages.create(
        model = CLAUDE_MODEL,
        max_tokens = 150,
        messages = [{"role": "user", "content": judge_prompt}],
    )
    raw = response.content[0].text.strip()

    try:
        # strip stray markdown fences if the model added them anyway
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)

    except (json.JSONDecodeError, IndexError):
        print(f"  (judge scoring parse failed this round, using neutral default)")
        return {"a_score": 5, "b_score": 5, "repeating": False}


def call_final_judge(transcript, topic) -> str:
    full_debate = "\n\n".join(
        f"[{t['speaker']}]: {t['text']}" for t in transcript
    )

    factcheck_prompt = (
        f"Here is a completed debate on '{topic}':\n\n{full_debate}\n\n"
        f"List up to 3 specific factual claims worth fact-checking, one per line, "
        f"as plain search queries. If nothing is worth checking, respond with exactly: "
        f"NOTHING_TO_CHECK"
    )

    decision = claude_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=150,
        messages=[{"role": "user", "content": factcheck_prompt}],
    )

    decision_text = decision.content[0].text.strip()

    factcheck_block = ""
    if "NOTHING_TO_CHECK" not in decision_text:
        queries = [q.strip("- ").strip() for q in decision_text.splitlines() if q.strip()]
        checks = [f'[Fact-check: "{q}"]\n{tavily_search(q)}' for q in queries[:3]]
        factcheck_block = "\n\n".join(checks)

    judge_prompt = f"You are an impartial debate judge. Topic: '{topic}'.\n\nTranscript:\n\n{full_debate}\n\n"
    if factcheck_block:
        judge_prompt += f"Fact-check results:\n\n{factcheck_block}\n\nFactor these into your judgment.\n\n"
    judge_prompt += (
        f"Judge this debate. Give:\n1. A winner (A or B)\n2. 2-3 sentences of reasoning\n"
        f"3. One weakness for each side\n4. Any factual claims you checked and whether they held up\n"
        f"Be strict and impartial — do not default to a tie unless truly warranted."
    )

    response = claude_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=900,
        messages=[{"role": "user", "content": judge_prompt}],
    )
    return response.content[0].text.strip()

# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------

def run_debate():
    topic, stance_a, stance_b = get_debate_setup()
    transcript = []
    score_log = []  # one entry per round: {"round":, "a_score":, "b_score":}

    print(f"=== DEBATE: {topic} ===\n")
    print(f"A (FOR): {stance_a}")
    print(f"B (AGAINST): {stance_b}\n")

    round_num = 0

    while round_num < MAX_ROUNDS:
        round_num += 1
        print(f"--- Round {round_num} ---")

        reply_a = call_claude(transcript, topic, stance_a)
        transcript.append({"round": round_num, "speaker": "A", "text": reply_a})
        print(f"\n[A]: {reply_a}\n")

        reply_b = call_gemini(transcript, topic, stance_b)
        transcript.append({"round": round_num, "speaker": "B", "text": reply_b})
        print(f"[B]: {reply_b}\n")

        judge_result = call_round_judge(transcript, topic, round_num)
        a_score = judge_result.get("a_score", 5)
        b_score = judge_result.get("b_score", 5)
        repeating = judge_result.get("repeating", False)
        score_log.append({"round": round_num, "a_score": a_score, "b_score": b_score})

        running_a = sum(r["a_score"] for r in score_log)
        running_b = sum(r["b_score"] for r in score_log)

        print(f"  [Round score] A: {a_score}/10  B: {b_score}/10   "
              f"(running total — A: {running_a}, B: {running_b})\n")

        if round_num >= MIN_ROUNDS and repeating:
            print("  (Judge detected no new ground being covered — stopping early.)\n")
            break

    print("=== FINAL JUDGE ===\n")
    verdict = call_final_judge(transcript, topic)
    print(verdict)

    # Save everything to disk
    output = {
        "topic": topic,
        "agent_a_stance": stance_a,
        "agent_b_stance": stance_b,
        "rounds": round_num,
        "transcript": transcript,
        "score_log": score_log,
        "final_verdict": verdict,
        "timestamp": datetime.now().isoformat(),
    }

    filename = f"debate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {filename}")


if __name__ == "__main__":
    run_debate()