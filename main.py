"""
Three-step AI content pipeline.

This project demonstrates a pure workflow, not an autonomous agent:
1. Prompt chaining: extract facts from article text.
2. Parallelization: generate three content formats concurrently.
3. Evaluator/optimizer: score the outputs and choose the strongest one.
"""

import asyncio
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import APIError, AsyncOpenAI, OpenAIError, RateLimitError


load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# A short practice article, written for this demo, about a reported May 2026
# Xi-Trump meeting. Keep sample text compact so learners can focus on the
# workflow instead of a long source document.
SAMPLE_ARTICLE = """
In May 2026, President Donald Trump and Chinese President Xi Jinping held a
high-profile meeting aimed at stabilizing U.S.-China relations after months of
tariff pressure, technology restrictions, and security disputes.

The meeting produced a warmer public tone but no sweeping joint agreement.
Both sides said they wanted more predictable relations and continued dialogue.
Trade was a central topic, including market access, aircraft purchases,
agricultural exports, energy, and possible Chinese investment in the United
States. Officials also discussed regional security issues, including Taiwan,
where Beijing continued to press Washington to oppose Taiwanese independence
more explicitly while U.S. officials said existing policy had not changed.

The leaders also touched on broader security and energy concerns, including
Middle East instability and the importance of keeping global shipping lanes
open. Analysts said the meeting lowered the temperature between the two powers,
but many difficult issues remained unresolved, especially tariffs, advanced
technology controls, military competition, and Taiwan. Follow-up talks were
expected later in the year.
"""


class PipelineError(Exception):
    """Raised when the workflow cannot complete cleanly."""


def parse_json_response(text: str, expected_type: type = dict) -> Any:
    """Parse model JSON and fail with a readable error if it is malformed."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"The model returned invalid JSON: {exc}") from exc

    if not isinstance(data, expected_type):
        raise PipelineError(
            f"Expected JSON {expected_type.__name__}, got {type(data).__name__}."
        )

    return data


def require_keys(data: dict[str, Any], keys: set[str], label: str) -> None:
    """Validate that a JSON object includes the fields this workflow needs."""
    missing = keys - set(data)
    if missing:
        raise PipelineError(f"{label} is missing required keys: {sorted(missing)}")


async def call_llm_json(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Call the OpenAI API and ask for a JSON object response."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise PipelineError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    client = AsyncOpenAI(api_key=api_key)

    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
    except RateLimitError as exc:
        raise PipelineError("OpenAI rate limit hit. Please wait and try again.") from exc
    except APIError as exc:
        raise PipelineError(f"OpenAI API error: {exc}") from exc
    except OpenAIError as exc:
        raise PipelineError(f"OpenAI client error: {exc}") from exc

    content = response.choices[0].message.content
    if not content:
        raise PipelineError("The model returned an empty response.")

    return parse_json_response(content)


async def extract_facts(article: str) -> dict[str, Any]:
    """Step 1: Extract key facts from raw article text with one LLM call."""
    system_prompt = """
You extract key facts from news articles. Return only valid JSON.

Use this schema:
{
  "headline": "short neutral headline",
  "main_event": "one-sentence description of what happened",
  "people": ["person or group"],
  "topics": ["topic"],
  "key_points": ["specific fact from the article"],
  "unresolved_issues": ["issue that remains unresolved"],
  "tone": "brief description of the article's tone"
}

Do not add facts that are not in the article.
"""
    facts = await call_llm_json(system_prompt, f"Article:\n{article}")
    require_keys(
        facts,
        {
            "headline",
            "main_event",
            "people",
            "topics",
            "key_points",
            "unresolved_issues",
            "tone",
        },
        "Extracted facts",
    )
    return facts


async def generate_tweet(facts: dict[str, Any]) -> dict[str, str]:
    """Step 2a: Generate a short X/Twitter post from extracted facts."""
    system_prompt = """
You write concise, balanced X posts about geopolitics.
Return only valid JSON: {"format": "tweet", "content": "post text"}
Keep it under 280 characters. Avoid hype and unsupported claims.
"""
    output = await call_llm_json(system_prompt, f"Facts:\n{json.dumps(facts, indent=2)}")
    require_keys(output, {"format", "content"}, "Tweet output")
    return {"format": str(output["format"]), "content": str(output["content"])}


async def generate_linkedin(facts: dict[str, Any]) -> dict[str, str]:
    """Step 2b: Generate a professional LinkedIn post from extracted facts."""
    system_prompt = """
You write professional LinkedIn posts for a business audience.
Return only valid JSON: {"format": "linkedin", "content": "post text"}
Write 2-4 short paragraphs. Be neutral, useful, and specific.
"""
    output = await call_llm_json(system_prompt, f"Facts:\n{json.dumps(facts, indent=2)}")
    require_keys(output, {"format", "content"}, "LinkedIn output")
    return {"format": str(output["format"]), "content": str(output["content"])}


async def generate_summary(facts: dict[str, Any]) -> dict[str, str]:
    """Step 2c: Generate a concise summary from extracted facts."""
    system_prompt = """
You summarize news clearly and neutrally.
Return only valid JSON: {"format": "summary", "content": "summary text"}
Use 3-5 sentences and mention unresolved issues where relevant.
"""
    output = await call_llm_json(system_prompt, f"Facts:\n{json.dumps(facts, indent=2)}")
    require_keys(output, {"format", "content"}, "Summary output")
    return {"format": str(output["format"]), "content": str(output["content"])}


async def score_outputs(outputs: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Step 3: Score all outputs and select the best one."""
    system_prompt = """
You are a strict content quality evaluator. Return only valid JSON.

Score each output from 1 to 10 for factuality, clarity, audience_fit,
usefulness, and overall quality. Then pick the single best output.

For factuality, judge whether each output stays faithful to the provided
outputs and extracted facts. Do not penalize the sample article itself for
being a practice input.

Use this schema:
{
  "scores": {
    "tweet": {"factuality": 1, "clarity": 1, "audience_fit": 1, "usefulness": 1, "overall": 1},
    "linkedin": {"factuality": 1, "clarity": 1, "audience_fit": 1, "usefulness": 1, "overall": 1},
    "summary": {"factuality": 1, "clarity": 1, "audience_fit": 1, "usefulness": 1, "overall": 1}
  },
  "best_output": "tweet | linkedin | summary",
  "explanation": "why this output was chosen"
}
"""
    evaluation = await call_llm_json(
        system_prompt,
        f"Outputs:\n{json.dumps(outputs, indent=2)}",
    )
    require_keys(evaluation, {"scores", "best_output", "explanation"}, "Evaluation")

    if evaluation["best_output"] not in outputs:
        raise PipelineError("Evaluation selected an unknown best_output.")

    return evaluation


async def run_pipeline(article: str) -> dict[str, Any]:
    """Run the workflow once and return structured data for a UI or CLI."""
    if not article.strip():
        raise PipelineError("Please provide article text before running the pipeline.")

    # Step 1: prompt chain from article text to reusable structured facts.
    facts = await extract_facts(article)

    # Step 2: generate independent outputs concurrently with async/await.
    tweet, linkedin, summary = await asyncio.gather(
        generate_tweet(facts),
        generate_linkedin(facts),
        generate_summary(facts),
    )

    outputs = {
        "tweet": tweet,
        "linkedin": linkedin,
        "summary": summary,
    }

    # Step 3: evaluator/optimizer call scores the candidates and chooses one.
    evaluation = await score_outputs(outputs)
    best_name = evaluation["best_output"]

    return {
        "extracted_facts": facts,
        "generated_outputs": outputs,
        "quality_scores": evaluation["scores"],
        "selected_best_output": {
            "name": best_name,
            "output": outputs[best_name],
        },
        "why_it_was_chosen": evaluation["explanation"],
    }


async def main() -> None:
    """Run the full three-step workflow and print the final result."""
    result = await run_pipeline(SAMPLE_ARTICLE)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except PipelineError as exc:
        print(f"Pipeline failed: {exc}")
    except KeyboardInterrupt:
        print("Pipeline stopped by user.")
