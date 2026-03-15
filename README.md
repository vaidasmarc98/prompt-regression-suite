# Prompt Regression Suite

A CI/CD-integrated test framework for detecting regressions in LLM output quality over time. Built with Python, DeepEval, and GitHub Actions.

---

## What Problem This Solves

LLMs are non-deterministic. Model updates, prompt changes, or API shifts can silently degrade output quality — factual accuracy drops, hallucinations increase, instructions get ignored. This suite treats LLM behavior like any other software system: with automated, repeatable, versioned tests that run on every push.

---

## Features

- **Factual accuracy tests** — keyword-based ground truth validation
- **Hallucination detection** — flags responses that contradict expected facts
- **Instruction following tests** — verifies formatting and constraint compliance
- **Answer relevancy scoring** — DeepEval LLM-as-judge metrics (BLEU/ROUGE inspired)
- **CI/CD pipeline** — runs automatically on push, PR, and daily schedule via GitHub Actions
- **JUnit XML reports** — parseable test artifacts uploaded on every run

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core language |
| [DeepEval](https://github.com/confident-ai/deepeval) | LLM eval metrics (hallucination, relevancy, faithfulness) |
| Anthropic API | Model under test (Claude Haiku) |
| pytest | Test structure and parametrization |
| GitHub Actions | CI/CD automation |

---

## Project Structure

```
prompt-regression-suite/
├── prompts/
│   └── test_cases.json          # versioned prompt/expectation definitions
├── tests/
│   └── test_prompt_regression.py
├── reports/                     # generated test output (gitignored)
├── .github/workflows/
│   └── regression.yml           # CI pipeline definition
├── requirements.txt
└── README.md
```

---

## Running Locally

**1. Clone the repo and install dependencies**
```bash
git clone https://github.com/YOUR_USERNAME/prompt-regression-suite.git
cd prompt-regression-suite
pip install -r requirements.txt
```

**2. Set your API keys**
```bash
export ANTHROPIC_API_KEY=your_key_here
export OPENAI_API_KEY=your_key_here   # used by DeepEval's LLM-as-judge
```

Or create a `.env` file:
```
ANTHROPIC_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
```

**3. Run the full suite**
```bash
pytest tests/ -v
```

**4. Run a specific category**
```bash
pytest tests/ -v -k "hallucination"
```

---

## Adding Test Cases

All test cases live in `prompts/test_cases.json`. Add a new object following this schema:

```json
{
  "id": "tc_006",
  "category": "factual_accuracy",
  "prompt": "Your prompt here",
  "expected_keywords": ["expected", "keywords"],
  "min_similarity_score": 0.85,
  "max_tokens": 100
}
```

**Categories:** `factual_accuracy` | `hallucination` | `instruction_following`

---

## CI Pipeline

The GitHub Actions workflow (`.github/workflows/regression.yml`) triggers on:
- Every push to `main`
- Every pull request targeting `main`
- Daily at 08:00 UTC (catches model drift without any code changes)
- Manual trigger via the GitHub Actions UI

Test results are uploaded as a JUnit XML artifact on every run.

To enable: add `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` as repository secrets under **Settings → Secrets and variables → Actions**.

---

## Example Output

```
tests/test_prompt_regression.py::test_factual_accuracy[tc_001] PASSED
tests/test_prompt_regression.py::test_factual_accuracy[tc_005] PASSED
tests/test_prompt_regression.py::test_hallucination[tc_002] PASSED
tests/test_prompt_regression.py::test_hallucination[tc_004] PASSED
tests/test_prompt_regression.py::test_instruction_following[tc_003] PASSED
tests/test_prompt_regression.py::test_all_cases_covered PASSED

6 passed in 4.31s
```

---

## Author

Vaidas Marcinkevicius · [linkedin.com/in/vaidasmarc](https://linkedin.com/in/vaidasmarc)
