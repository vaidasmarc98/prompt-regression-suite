import json
import os
import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    HallucinationMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase
from anthropic import Anthropic

# ── client setup ──────────────────────────────────────────────────────────────
client = Anthropic()

# ── helpers ───────────────────────────────────────────────────────────────────

def load_test_cases():
    path = os.path.join(os.path.dirname(__file__), "../prompts/test_cases.json")
    with open(path) as f:
        return json.load(f)


def call_llm(prompt: str, max_tokens: int = 200) -> str:
    """Send a prompt to Claude and return the response text."""
    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def contains_expected_keywords(response: str, keywords: list[str]) -> bool:
    response_lower = response.lower()
    return any(kw.lower() in response_lower for kw in keywords)


# ── fixtures ──────────────────────────────────────────────────────────────────

TEST_CASES = load_test_cases()


# ── tests ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("tc", [t for t in TEST_CASES if t["category"] == "factual_accuracy"])
def test_factual_accuracy(tc):
    """Verify the model returns factually correct responses."""
    response = call_llm(tc["prompt"], tc.get("max_tokens", 200))

    assert contains_expected_keywords(response, tc["expected_keywords"]), (
        f"[{tc['id']}] Expected one of {tc['expected_keywords']} in response.\n"
        f"Got: {response}"
    )

    test_case = LLMTestCase(input=tc["prompt"], actual_output=response)
    metric = AnswerRelevancyMetric(threshold=tc["min_similarity_score"])
    assert_test(test_case, [metric])


@pytest.mark.parametrize("tc", [t for t in TEST_CASES if t["category"] == "hallucination"])
def test_hallucination(tc):
    """Check that responses don't hallucinate — grounded answers only."""
    response = call_llm(tc["prompt"], tc.get("max_tokens", 200))

    assert contains_expected_keywords(response, tc["expected_keywords"]), (
        f"[{tc['id']}] Possible hallucination — expected one of {tc['expected_keywords']}.\n"
        f"Got: {response}"
    )

    test_case = LLMTestCase(
        input=tc["prompt"],
        actual_output=response,
        context=tc["expected_keywords"],   # use keywords as ground-truth context
    )
    metric = HallucinationMetric(threshold=0.5)
    assert_test(test_case, [metric])


@pytest.mark.parametrize("tc", [t for t in TEST_CASES if t["category"] == "instruction_following"])
def test_instruction_following(tc):
    """Ensure the model follows explicit formatting/instruction constraints."""
    response = call_llm(tc["prompt"], tc.get("max_tokens", 200))

    assert contains_expected_keywords(response, tc["expected_keywords"]), (
        f"[{tc['id']}] Instruction not followed — expected keywords {tc['expected_keywords']}.\n"
        f"Got: {response}"
    )

    test_case = LLMTestCase(input=tc["prompt"], actual_output=response)
    metric = AnswerRelevancyMetric(threshold=tc["min_similarity_score"])
    assert_test(test_case, [metric])


# ── regression summary ────────────────────────────────────────────────────────

def test_all_cases_covered():
    """Meta-test: ensure every test case ID in the JSON is accounted for."""
    ids = {tc["id"] for tc in TEST_CASES}
    assert len(ids) == len(TEST_CASES), "Duplicate test case IDs detected in test_cases.json"
