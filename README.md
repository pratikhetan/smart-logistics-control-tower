# Smart Logistics Control Tower

## 1. Prerequisites

Install the following before setting up the project:

- Git
- Python 3.12
- [uv](https://docs.astral.sh/uv/)

Verify the tools:

```bash
git --version
python --version
uv --version
```

To let uv manage the project Python version, uv can download Python automatically:

```bash
uv python install 3.12
```

## 2. Initial setup

Clone the repository and move into the project directory:

```bash
git clone <repository-url>
cd smart-logistics-control-tower
```

Create or confirm the working branch:

```bash
git switch feature/laptop-support-scaffold
git pull --ff-only
```

Use uv to create the local virtual environment and install the locked dependencies:

```bash
uv sync --locked
```

The `.python-version` file selects Python 3.12. The `.venv` directory is local to each developer and should not be committed. The `uv.lock` file is committed so everyone gets the same dependency versions.

### 2.1 Optional environment variables

If a feature requires API credentials, create a local `.env` file in the repository root:

```dotenv
# Example
OPENAI_API_KEY=your-local-api-key
```

Never commit real API keys or credentials. Keep secret values in `.env`, `.env.local`, or the environment/secret manager used by the team.

### 2.2 Verify the setup

Check that uv is using the project environment and that core imports work:

```bash
uv run python --version
uv run python -c "from laptop_support.ontology import IssueCategory; print(IssueCategory.THERMAL.value)"
```

## 3. Branching strategy

Use short-lived branches based on the main development branch:

```text
main
└── feature/<user-story-or-short-description>
    └── optionally, task/<task-description>
```

Recommended workflow:

1. Start from the latest base branch:

   ```bash
   git switch main
   git pull --ff-only
   ```

2. Create a feature branch using the user-story number:

   ```bash
   git switch -c feature/LSC-001-conversational-agent
   ```

3. Keep the branch focused on one user story or task.
4. Pull or rebase updates from `main` regularly.
5. Run tests before pushing.
6. Push the branch and open a pull request for peer review.
7. Delete the feature branch after it has been merged.

Example branch names:

- `feature/LSC-001-conversational-agent`
- `fix/LSC-014-timeout-handling`
- `docs/LSC-020-onboarding-guide`

## 4. Commit format

Use this format for commit messages:

```text
[userstory number]:userstory description- task performed
```

Examples:

```text
[LSC-000]:Create project structure- add uv-compatible framework
[LSC-001]:Conversational Agent- define the six-category taxonomy
[LSC-002]:Retrieval Agent- add resolved-case search tests
```

Guidelines:

- Use the Jira/user-story number, such as `LSC-000`, inside brackets.
- Keep the user-story description concise.
- Describe the actual implementation or task after the hyphen.
- Use an imperative, positive description.
- Do not commit secrets, generated virtual environments, cache files, or local configuration.

Example commit:

```bash
git add pyproject.toml uv.lock README.md
git commit -m "[LSC-000]:Create project structure- add uv-compatible framework"
```

## 5. Test case strategy

Tests should live in `tests/` and follow the `test_*.py` or `*_test.py` naming conventions.

Use the following test levels:

- **Unit tests:** validate individual functions, classes, taxonomy values, parsing, and guardrail behavior.
- **Integration tests:** validate interactions between agents, graph routing, the MCP server, database access, retrieval, and external services.
- **Streamlit tests:** validate UI state and page behavior where possible without a live external API.
- **Evaluation tests:** compare agent responses against curated examples in `laptop-support/data/resolved_cases.json`.
- **Regression tests:** add a test whenever fixing a bug, including the previously failing input and expected result.

Write tests that are:

- Deterministic and independent of developer machines.
- Fast by default.
- Mocked at external boundaries such as OpenAI and network services.
- Clear about the setup, action, and expected result.
- Small enough to isolate failures.

## 6. Test execution with uv

Install or update development dependencies:

```bash
uv sync --locked
uv add --dev pytest
```

Run the complete test suite:

```bash
uv run pytest
```

Run a specific test file:

```bash
uv run pytest tests/test_ontology.py
```

Run a specific test:

```bash
uv run pytest tests/test_ontology.py::test_issue_categories
```

Run tests with useful debugging output:

```bash
uv run pytest -v
uv run pytest -x
uv run pytest --maxfail=1
```

To add a test dependency later:

```bash
uv add --dev <package-name>
uv lock
uv sync --locked
```

For pull requests, run at least the complete test suite and confirm it passes before requesting review.

## 7. Running the application

Start the Streamlit support application:

```bash
uv run streamlit run laptop-support/app.py
```

Streamlit normally prints a local URL such as `http://localhost:8501`. Open that URL in a browser.

Start the FastMCP server entry point:

```bash
uv run python laptop-support/mcp_server.py
```

Run an ad-hoc Python module or script inside the uv environment:

```bash
uv run python <path-to-script.py>
```

If dependencies change, refresh the lockfile and environment before rerunning:

```bash
uv lock
uv sync --locked
```

## 8. Before opening a pull request

Run these checks from the repository root:

```bash
uv sync --locked
uv run pytest
git --no-pager diff --check
git --no-pager status
```

Review the diff, confirm no secrets or generated files are included, and then push the feature branch.

## 9. Guardrails (LSC-014)

`laptop-support/guardrails.py` adds deterministic input and output guardrails as LangGraph nodes. It does not use the network; an optional LLM classifier can be plugged in.

Graph wiring:

```text
START -> input_guard -> blocked_or_ok --ok------> classify -> ... -> planner -> output_guard -> END
                                      \-blocked-> output_guard (canned reply)
```

- `input_guard` / `check_input(message)` normalises the text by removing zero-width characters and folding full-width and homoglyph characters. It then blocks the message for one of these reasons: `prompt_injection`, `security_bypass`, `off_topic`, `empty` or `too_long`.
  - Injection detection covers English, Hinglish, Hindi, Spanish, French and German, as well as spaced, leetspeak and base64 obfuscation.
  - It marks swollen battery, leak, burning smell, smoke and shock reports as `severity="critical"` (Dispatch without probing). A liquid spill alone is `severity="high"`, so the Dialog Manager still asks for serial and pincode.
  - It masks emails, phone numbers, cards, Aadhaar, PAN and serials or asset tags. Pincodes are kept for Dispatch.
- `filter_retrieved(passages)` drops KB or case passages that contain injected instructions. Call it on the retriever output before planning.
- `output_guard` / `review_reply(reply, state, rewriter)` checks the reply against `REPLY_CHECKS`:
  - no unsafe repair steps (opening the case, handling the battery, rice, hair dryer);
  - stop-use and unplug guidance first on the turn a hazard (`critical:*` flag) is reported;
  - no "power it on" after liquid damage;
  - every plan step cites an id in `retrieved`;
  - no cost, warranty or replacement promises;
  - no PII and no system-prompt leaks.

  On a violation it calls `rewriter` once; if the reply still fails, it falls back to a safe reply.
- `CHECKS` / `failed_checks(reply, state)` share the signature `(reply, state) -> bool`, so the evals (LSC-018) can reuse them.

State contract (to confirm with the graph owner):
- `guard_flags: list[str]` is replaced on every turn.
- The node raises `severity` to `"high"` or `"critical"` and never lowers it within a conversation.
- The raw serial goes only into `device["serial"]`; the message text is masked in place by replacing the message with the same id.
- The planner fills `plan.steps[].citations` and `retrieved[].id`.

Run the red-team set (attacks, benign near-misses, PII, safety, poisoned passages and output cases):

```bash
uv run pytest -q tests/test_guardrails.py
uv run python laptop-support/redteam_set.py   # prints block rate and false-block rate
```

Known limitations: a line starting with `System:` is treated as a fake delimiter. "Spilled coffee on the desk, not the laptop" still raises high severity, which errs on the safe side. Paraphrased attacks that avoid every keyword need the optional LLM guard (`build_llm_guard(model)` passed to `make_input_guard`).
