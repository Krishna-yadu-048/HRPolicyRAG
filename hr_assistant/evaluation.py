"""20 · evaluation — answer-quality scoring, uploaded to LangSmith.

Runs the real HR agent against evaluation_dataset.TEST_CASES (19) and scores
each answer on two dimensions with an LLM judge:

  1. CORRECTNESS  — matches the human-verified reference from the policy text?
  2. GROUNDEDNESS — every claim supported by the retrieved chunks?

Both land in LangSmith as a Dataset + Experiment so quality can be compared
across runs. This is a quick check of answer wording. Whether the agent uses its
tools and changes the right records is measured by `python -m evals`.

The judge is Groq's `openai/gpt-oss-120b` — a different family
from the app's Gemini, reached via langchain-openai's ChatOpenAI.
"""

import logging
import uuid

from langchain_openai import ChatOpenAI
from langsmith import Client
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT, RAG_GROUNDEDNESS_PROMPT

from hr_assistant import config, thread_memory
from hr_assistant.evaluation_dataset import DATASET_NAME, TEST_CASES
from hr_assistant.identity import GUEST
from hr_assistant.pipeline import ask, build_reliability_assistant, thread_key
from hr_assistant.tracing import check_langsmith_tracing

logger = logging.getLogger(__name__)


def judge_llm() -> ChatOpenAI:
    """Groq gpt-oss-120b via the OpenAI-compatible endpoint."""
    if not config.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set — needed for the eval judge (see .env).")
    return ChatOpenAI(
        model=config.JUDGE_MODEL_NAME,
        base_url=config.GROQ_BASE_URL,
        api_key=config.GROQ_API_KEY,
        temperature=0,
    )


def _sync_dataset(client: Client):
    """Make the LangSmith dataset match TEST_CASES: add new questions and
    update changed reference answers. Older versions reused an existing
    dataset as it was, so edits in code had no effect."""
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(dataset_name=DATASET_NAME)

    existing = {e.inputs["question"]: e for e in client.list_examples(dataset_id=dataset.id)}
    new = [c for c in TEST_CASES if c["question"] not in existing]
    if new:
        client.create_examples(
            dataset_id=dataset.id,
            examples=[{"inputs": {"question": c["question"]}, "outputs": {"answer": c["answer"]}} for c in new],
        )
    changed = 0
    for case in TEST_CASES:
        example = existing.get(case["question"])
        if example and (example.outputs or {}).get("answer") != case["answer"]:
            client.update_example(example.id, outputs={"answer": case["answer"]})
            changed += 1
    logger.info("Dataset '%s': %d added, %d updated.", DATASET_NAME, len(new), changed)
    return dataset


def _retrieved_text(agent, thread_id: str) -> str:
    """What the search tool returned in this thread. Groundedness is judged on
    the text the agent really saw, not on a second search."""
    messages = agent.get_state(thread_memory.thread_config(thread_id)).values.get("messages", [])
    return "\n\n".join(str(m.content) for m in messages if m.type == "tool")


def run_evaluation():
    """Update the dataset and run correctness + groundedness."""
    check_langsmith_tracing()
    client = Client()
    dataset = _sync_dataset(client)

    agent, cache = build_reliability_assistant()

    def target(inputs: dict) -> dict:
        """Run one question through the real secured agent — the same ask()
        as app.py/main.py. A fresh thread_id per question keeps them
        independent."""
        thread_id = f"eval-{uuid.uuid4()}"
        answer = ask(agent, cache, inputs["question"], thread_id=thread_id)
        return {"answer": answer, "context": _retrieved_text(agent, thread_key(GUEST, thread_id))}

    judge = judge_llm()  # one client, shared by both evaluators
    correctness_evaluator = create_llm_as_judge(
        prompt=CORRECTNESS_PROMPT, feedback_key="correctness", judge=judge,
    )
    groundedness_judge = create_llm_as_judge(
        prompt=RAG_GROUNDEDNESS_PROMPT, feedback_key="groundedness", judge=judge,
    )

    def groundedness_evaluator(outputs: dict, **kwargs) -> dict:
        """Answer supported by the retrieved context, not invented."""
        return groundedness_judge(outputs={"answer": outputs["answer"]}, context=outputs["context"])

    logger.info("Running evaluation against dataset '%s' — judge: %s", DATASET_NAME, config.JUDGE_MODEL_NAME)
    return client.evaluate(
        target,
        data=dataset.name,
        evaluators=[correctness_evaluator, groundedness_evaluator],
        experiment_prefix="hr-policy-eval",
        description="HR policy assistant — correctness + groundedness (Groq gpt-oss-120b judge)",
    )
