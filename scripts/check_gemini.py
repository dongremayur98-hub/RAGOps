"""M0.2 smoke test: proves that the Gemini key, models, embeddings and structured output work.

Run from the repo root:
    uv run python scripts/check_gemini.py

It makes 4 small API calls (plus a model list) and sends only the made-up sample text below.
Each check prints PASS or FAIL, and the script exits with status 1 if any check failed.
"""

import math
import sys
import time

from google import genai
from google.genai import types
from pydantic import BaseModel

from ragops.config import ModelPrice, Settings

# Public, made-up text only: on the free tier Google may use what we send.
SAMPLE_TEXTS = [
    "The Eiffel Tower is in Paris, France. It was completed in 1889.",
    "Employees accrue 1.5 days of paid leave for each full month of service.",
    "Invoices must be approved by a department head before payment.",
]

QUESTION_PROMPT = (
    "Answer using only the source below. If the source does not contain the answer, "
    "set answer_found to false and leave answer empty.\n\n"
    '<source id="S1">The Eiffel Tower is in Paris, France. It was completed in 1889.</source>\n\n'
    "Question: In which year was the Eiffel Tower completed?"
)
EXPECTED_ANSWER_FRAGMENT = "1889"

# A norm this close to 1 counts as "normalized".
NORM_TOLERANCE = 0.01


class GroundedAnswer(BaseModel):
    """The JSON shape we ask the model to return."""

    answer_found: bool
    answer: str


# Creates the Gemini client with an explicit timeout and retries.
# Without retry_options the SDK never retries, so a single 429 or 503 would fail the call.
def build_client(settings: Settings) -> genai.Client:
    http_options = types.HttpOptions(
        timeout=60_000,  # milliseconds
        retry_options=types.HttpRetryOptions(attempts=3),  # retries 408, 429 and 5xx
    )
    return genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=http_options,
    )


# Turns token counts into an estimated paid-tier cost, so we know what a call would cost
# once billing is on (free-tier calls cost nothing).
def estimate_cost_usd(price: ModelPrice, input_tokens: int, output_tokens: int) -> float:
    input_cost = input_tokens * price.input_usd_per_million_tokens
    output_cost = output_tokens * price.output_usd_per_million_tokens
    return (input_cost + output_cost) / 1_000_000


# Computes the length of a vector; normalized embeddings have length 1.
def vector_norm(vector: list[float]) -> float:
    total = 0.0
    for value in vector:
        total += value * value
    return math.sqrt(total)


# Check 1: the key works and every configured model exists with the ability we need.
def check_models(client: genai.Client, settings: Settings) -> bool:
    actions_by_model = {}
    for model in client.models.list():
        short_name = model.name.removeprefix("models/")
        actions_by_model[short_name] = model.supported_actions or []
    print(f"  {len(actions_by_model)} models visible to this key")

    required = [
        (settings.generation_model, "generateContent"),
        (settings.judge_model, "generateContent"),
        (settings.embedding_model, "embedContent"),
    ]
    all_found = True
    for model_name, action in required:
        if model_name not in actions_by_model:
            print(f"  MISSING  {model_name}")
            all_found = False
        elif action not in actions_by_model[model_name]:
            print(f"  {model_name} exists but does not support {action}")
            all_found = False
        else:
            print(f"  ok       {model_name} supports {action}")
    return all_found


# Check 2: one vector per text, with the configured size and length about 1.
# Also measures what a plain list of strings returns, because the docs disagree.
def check_embeddings(client: genai.Client, settings: Settings) -> bool:
    documents = []
    for text in SAMPLE_TEXTS:
        documents.append(f"title: none | text: {text}")
    config = types.EmbedContentConfig(output_dimensionality=settings.embedding_dimensions)

    plain_response = client.models.embed_content(
        model=settings.embedding_model, contents=documents, config=config
    )
    print(
        f"  plain list of {len(documents)} strings   -> {len(plain_response.embeddings)} vector(s)"
    )

    contents = []
    for document in documents:
        contents.append(types.Content(parts=[types.Part(text=document)]))
    response = client.models.embed_content(
        model=settings.embedding_model, contents=contents, config=config
    )
    print(f"  one Content per text ({len(contents)})  -> {len(response.embeddings)} vector(s)")

    all_ok = len(response.embeddings) == len(documents)
    for index, embedding in enumerate(response.embeddings, start=1):
        dimensions = len(embedding.values)
        norm = vector_norm(embedding.values)
        size_ok = dimensions == settings.embedding_dimensions
        norm_ok = abs(norm - 1.0) < NORM_TOLERANCE
        print(f"  vector {index}: {dimensions} dimensions, norm {norm:.4f}")
        all_ok = all_ok and size_ok and norm_ok

    if response.usage_metadata and response.usage_metadata.prompt_token_count:
        input_tokens = response.usage_metadata.prompt_token_count
        price = settings.model_prices[settings.embedding_model]
        cost = estimate_cost_usd(price, input_tokens, 0)
        print(f"  tokens: input {input_tokens} | est. paid cost ${cost:.6f}")
    return all_ok


# Prints token usage and cost in the same format for both generation APIs.
def print_generation_usage(
    settings: Settings, seconds: float, input_tokens: int, output_tokens: int, thought_tokens: int
) -> None:
    price = settings.model_prices[settings.generation_model]
    cost = estimate_cost_usd(price, input_tokens, output_tokens + thought_tokens)
    print(
        f"  tokens: input {input_tokens} | output {output_tokens} | thinking {thought_tokens}"
        f" | {seconds:.2f}s | est. paid cost ${cost:.6f}"
    )


# Returns True when the parsed answer is the one the source supports.
def answer_is_correct(answer: GroundedAnswer) -> bool:
    print(f"  parsed: {answer.model_dump()}")
    return answer.answer_found and EXPECTED_ANSWER_FRAGMENT in answer.answer


# Check 3: structured JSON through client.models.generate_content (stateless).
def check_generate_content(client: genai.Client, settings: Settings) -> bool:
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=GroundedAnswer,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        max_output_tokens=256,  # includes thinking tokens
    )
    start = time.perf_counter()
    response = client.models.generate_content(
        model=settings.generation_model, contents=QUESTION_PROMPT, config=config
    )
    seconds = time.perf_counter() - start

    usage = response.usage_metadata
    print_generation_usage(
        settings,
        seconds,
        input_tokens=usage.prompt_token_count or 0,
        output_tokens=usage.candidates_token_count or 0,
        thought_tokens=usage.thoughts_token_count or 0,
    )
    return answer_is_correct(response.parsed)


# Check 4: the same request through the Interactions API.
# store=False because by default Google keeps interactions on its servers.
def check_interactions(client: genai.Client, settings: Settings) -> bool:
    start = time.perf_counter()
    interaction = client.interactions.create(
        model=settings.generation_model,
        input=QUESTION_PROMPT,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": GroundedAnswer.model_json_schema(),
        },
        generation_config={"thinking_level": "minimal", "max_output_tokens": 256},
        store=False,
    )
    seconds = time.perf_counter() - start

    usage = interaction.usage
    print_generation_usage(
        settings,
        seconds,
        input_tokens=usage.total_input_tokens or 0,
        output_tokens=usage.total_output_tokens or 0,
        thought_tokens=usage.total_thought_tokens or 0,
    )
    return answer_is_correct(GroundedAnswer.model_validate_json(interaction.output_text))


# Runs every check, keeps going after a failure, and prints a summary.
def main() -> int:
    settings = Settings()
    client = build_client(settings)
    print(f"Prices last checked on {settings.prices_checked_on}")

    checks = [
        ("Models", check_models),
        ("Embeddings", check_embeddings),
        ("Structured output: generate_content", check_generate_content),
        ("Structured output: Interactions API", check_interactions),
    ]
    results = []
    for check_name, check_function in checks:
        print(f"\n== {check_name}")
        try:
            passed = check_function(client, settings)
        except Exception as error:  # report every failure, then continue with the next check
            print(f"  error: {type(error).__name__}: {error}")
            passed = False
        results.append((check_name, passed))

    print("\n== Summary")
    for check_name, passed in results:
        print(f"  {'PASS' if passed else 'FAIL'}  {check_name}")

    all_passed = True
    for _, passed in results:
        all_passed = all_passed and passed
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
