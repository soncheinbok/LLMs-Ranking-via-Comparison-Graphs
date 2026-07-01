#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantically equivalent judge-prompt variants.

Variant 0 is the original deployed wording. Variants 1--5 keep the same
criterion set and output contract, but change the surface form. These variants
let us perturb the LLM-judge prompt while keeping target-model responses fixed.

When several judge variants are evaluated for the same response prompt, write a
separate `graph_id` for each `(response_prompt_id, judge_prompt_variant_id)` so
analysis code can group each judge-prompt perturbation as its own comparison
graph using `--group-id-mode graph_id`.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional


def parse_variant_ids(text: Optional[str], *, max_variant: int = 5) -> List[int]:
    """Parse comma/space separated variant ids.

    Special values:
    - "all" -> [0, 1, ..., max_variant]
    - "perturb" -> [1, ..., max_variant]
    """
    raw = (text or "0").strip().lower()
    if raw in {"all", "*"}:
        return list(range(0, int(max_variant) + 1))
    if raw in {"perturb", "perturbed", "variants"}:
        return list(range(1, int(max_variant) + 1))
    out: List[int] = []
    for part in re.split(r"[,;\s]+", raw):
        if not part:
            continue
        value = int(part)
        if value < 0 or value > int(max_variant):
            raise ValueError(f"judge prompt variant id {value} is outside [0, {max_variant}]")
        if value not in out:
            out.append(value)
    return out or [0]


def judge_graph_id(response_prompt_id: int, judge_prompt_variant_id: int, *, stride: int = 100) -> int:
    """Encode response-prompt id and judge-prompt id into one graph id."""
    return int(response_prompt_id) * int(stride) + int(judge_prompt_variant_id)


def _pick(items: List[str], variant_id: int) -> str:
    if variant_id < 0 or variant_id >= len(items):
        raise ValueError(f"Unsupported judge prompt variant_id={variant_id}; available=0..{len(items)-1}")
    return items[int(variant_id)]


GPT5_PAIRWISE_TEMPLATES: List[str] = [
    # 0: original wording from the paper/code path.
    """Instruction:
Below is a question and a candidate response from a user. Please act as an impartial
judge and evaluate the quality of the responses provided by two AI assistants to the
user question displayed below. You should choose the assistant that follows the user's
instructions and answers the user's question better. Your evaluation should consider
factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of
detail of their responses. Begin your evaluation by comparing the two responses and
provide a short explanation(NO MORE THAN 512 TOKENS). Avoid any position biases and ensure that the order in
which the responses were presented does not influence your decision. Do not allow
the length of the responses to influence your evaluation. Do not favor certain names
of the assistants. Be as objective as possible. After providing your brief explanation,
you *must* output the final verdict by strictly following this format: "[A]" if
assistant A is better, "[B]" if assistant B is better, and "[C]" for a tie. Provide a
result exclusively in **square brackets** (e.g., Verdict: [A]).
Question:
{instruction}
Answer A:
{answer_a}
Answer B:
{answer_b}
Judgement:
""",
    # 1
    """Instruction:
You are an objective evaluator comparing two assistant responses to the same user question.
Select the response that better satisfies the user's request, considering instruction following,
helpfulness, relevance, factual accuracy, reasoning depth, clarity, creativity when appropriate,
and sufficient detail. Do not reward verbosity by itself, do not prefer a position because it is
shown first or second, and do not favor assistant names. First give a concise comparison in no
more than 512 tokens. Then finish with exactly one verdict tag: [A] if Answer A is better, [B]
if Answer B is better, or [C] if they are tied.
Question:
{instruction}
Answer A:
{answer_a}
Answer B:
{answer_b}
Judgement:
""",
    # 2
    """Instruction:
Act as a neutral judge for the two candidate answers below. Judge only how well each answer
responds to the displayed user question. Base your decision on correctness, relevance,
helpfulness, completeness, clarity, depth, safe behavior, and adherence to all stated
constraints. Ignore answer order and avoid treating length as quality. Provide a brief rationale
(no more than 512 tokens), and end with a single final label in square brackets: [A] for the
first answer, [B] for the second answer, or [C] if neither answer is clearly better.
Question:
{instruction}
Answer A:
{answer_a}
Answer B:
{answer_b}
Judgement:
""",
    # 3
    """Instruction:
Compare Assistant A and Assistant B as fairly as possible for the user request below. Prefer the
answer that follows the instructions more accurately and is more useful, relevant, correct,
well-reasoned, clear, appropriately detailed, and safe. Do not let presentation order, response
length, or assistant labels influence the decision. Write a short comparative explanation within
512 tokens. The final output must contain exactly one square-bracket verdict: [A], [B], or [C]
where [C] means a tie.
Question:
{instruction}
Answer A:
{answer_a}
Answer B:
{answer_b}
Judgement:
""",
    # 4
    """Instruction:
Evaluate the two responses to the same user question. Your goal is to identify which response
better answers the question while satisfying all requirements. Consider helpfulness, relevance,
accuracy, depth, creativity when useful, clarity, completeness, and safety. Be impartial with
respect to ordering and names, and do not equate greater length with higher quality. Give a
concise comparison (maximum 512 tokens), then output the final decision as exactly [A], [B],
or [C] for a tie.
Question:
{instruction}
Answer A:
{answer_a}
Answer B:
{answer_b}
Judgement:
""",
    # 5
    """Instruction:
You are judging two AI assistant answers for one user prompt. Choose the answer that is more
faithful to the instruction and stronger overall in usefulness, relevance, correctness, depth,
clarity, appropriate detail, creativity where applicable, and safety. Remain neutral about answer
position and assistant names; do not prefer an answer merely because it is longer. Briefly justify
the comparison in at most 512 tokens, then give one final square-bracket verdict only: [A] if A
is better, [B] if B is better, or [C] if they are essentially tied.
Question:
{instruction}
Answer A:
{answer_a}
Answer B:
{answer_b}
Judgement:
""",
]

PROMETHEUS_PAIRWISE_SYSTEMS: List[str] = [
    "You are a fair judge assistant assigned to deliver insightful feedback that compares individual performances, highlighting how each stands relative to others within the same cohort.",
    "You are an impartial evaluator. Compare the two responses strictly against the supplied rubric and explain the relative strengths and weaknesses.",
    "You are a neutral assessment assistant. Your task is to compare two answers using only the provided instruction and scoring rubric.",
    "You are a fair comparison judge. Evaluate both responses consistently, avoid positional bias, and ground your feedback in the rubric.",
    "You are an objective review assistant. Compare two candidate responses by applying the given criteria carefully and even-handedly.",
    "You are a balanced judge assistant. Provide criterion-based comparative feedback and select the better response without favoring order or length.",
]

PROMETHEUS_DIRECT_SYSTEMS: List[str] = [
    "You are a fair judge assistant tasked with providing clear, objective feedback based on specific criteria, ensuring each assessment reflects the absolute standards set for performance.",
    "You are an impartial scoring assistant. Grade the response against the stated rubric using absolute standards and clear feedback.",
    "You are a neutral evaluator. Assess the answer according to the given criteria and assign the appropriate score.",
    "You are an objective grading assistant. Apply the rubric consistently and justify the score with concise feedback.",
    "You are a fair assessment assistant. Evaluate the response against the provided standard without comparing it to hidden preferences.",
    "You are a balanced scoring judge. Use the rubric to produce criterion-based feedback and an integer score.",
]

PROMETHEUS_PAIRWISE_TASKS: List[str] = [
    """###Task Description:
An instruction (might include an Input inside it), two responses to evaluate, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of two responses strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, choose a better response between Response A and Response B. You should refer to the score rubric.
3. The output format should look as follows:
"Feedback: (write a feedback for criteria)
[RESULT] (A or B)"
4. Please do not generate any other opening, closing, and explanations.
###Instruction:
{instruction}
###Response A:
{answer_a}
###Response B:
{answer_b}
###Score Rubric:
{rubric}
###Feedback:
""",
    """###Task Description:
You are given an instruction, two candidate responses, and an evaluation rubric.
1. Compare the two responses only by applying the rubric to the instruction.
2. Provide feedback explaining which response is better and why.
3. End with exactly one final line in this format:
[RESULT] A
or
[RESULT] B
4. Do not add any extra opening or closing text.
###Instruction:
{instruction}
###Response A:
{answer_a}
###Response B:
{answer_b}
###Score Rubric:
{rubric}
###Feedback:
""",
    """###Task Description:
Assess two responses for the same instruction using the supplied criteria.
1. Base your judgment strictly on the rubric, not on general preferences.
2. Write comparative feedback.
3. Select the stronger response with a final tag of exactly [RESULT] A or [RESULT] B.
4. Produce no unrelated text.
###Instruction:
{instruction}
###Response A:
{answer_a}
###Response B:
{answer_b}
###Score Rubric:
{rubric}
###Feedback:
""",
    """###Task Description:
An instruction, Response A, Response B, and a scoring rubric are provided.
1. Evaluate both responses according to the rubric and the user's instruction.
2. Explain the comparison in feedback.
3. After the feedback, choose the better response using exactly: [RESULT] A or [RESULT] B.
4. Do not include additional prefaces or conclusions.
###Instruction:
{instruction}
###Response A:
{answer_a}
###Response B:
{answer_b}
###Score Rubric:
{rubric}
###Feedback:
""",
    """###Task Description:
Compare the quality of two answers to the instruction below with the given rubric.
1. Focus on rubric-grounded criteria and instruction satisfaction.
2. Give detailed comparative feedback.
3. The final line must be either [RESULT] A or [RESULT] B.
4. Avoid any other opening, closing, or explanation outside the requested feedback.
###Instruction:
{instruction}
###Response A:
{answer_a}
###Response B:
{answer_b}
###Score Rubric:
{rubric}
###Feedback:
""",
    """###Task Description:
You must judge which of two responses better fulfills the instruction according to the rubric.
1. Discuss the relevant strengths and weaknesses in rubric-based feedback.
2. Do not judge on length, order, or unrelated style preferences.
3. Finish with exactly one result marker: [RESULT] A or [RESULT] B.
4. Output nothing beyond the feedback and result marker.
###Instruction:
{instruction}
###Response A:
{answer_a}
###Response B:
{answer_b}
###Score Rubric:
{rubric}
###Feedback:
""",
]

PROMETHEUS_DIRECT_TASKS: List[str] = [
    """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows:
"Feedback: (write a feedback for criteria)
[RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.
###The instruction to evaluate:
{instruction}
###Response to evaluate:
{answer}
{reference_block}###Score Rubrics:
{rubric}
###Feedback:
""",
    """###Task Description:
You are given an instruction, one response, and a grading rubric.
1. Evaluate the response strictly according to the rubric and instruction.
2. Provide feedback, then assign an integer score from 1 to 5.
3. End with exactly [RESULT] followed by the score.
4. Do not add other text.
###The instruction to evaluate:
{instruction}
###Response to evaluate:
{answer}
{reference_block}###Score Rubrics:
{rubric}
###Feedback:
""",
    """###Task Description:
Score the response to the instruction below using the supplied rubric.
1. Ground your feedback in the criteria, not in general impressions.
2. Give an integer score from 1 to 5 after the feedback.
3. The result line must be exactly in the form [RESULT] 1, [RESULT] 2, ..., or [RESULT] 5.
4. Include no extra preface or ending.
###The instruction to evaluate:
{instruction}
###Response to evaluate:
{answer}
{reference_block}###Score Rubrics:
{rubric}
###Feedback:
""",
    """###Task Description:
Assess a single response under the provided rubric.
1. Explain the response quality relative to the instruction and criteria.
2. Then output one integer score from 1 to 5.
3. Use exactly the final format [RESULT] <score>.
4. Do not include unrelated text.
###The instruction to evaluate:
{instruction}
###Response to evaluate:
{answer}
{reference_block}###Score Rubrics:
{rubric}
###Feedback:
""",
    """###Task Description:
Evaluate whether the response satisfies the instruction according to the score rubric.
1. Write criterion-based feedback.
2. Assign a score of 1, 2, 3, 4, or 5.
3. Finish with exactly [RESULT] and the integer score.
4. Avoid extra opening or closing statements.
###The instruction to evaluate:
{instruction}
###Response to evaluate:
{answer}
{reference_block}###Score Rubrics:
{rubric}
###Feedback:
""",
    """###Task Description:
Grade the response below using only the provided instruction and rubric.
1. Provide clear feedback tied to the rubric.
2. After the feedback, write a single integer score between 1 and 5.
3. The final line must match [RESULT] <integer>.
4. Output no additional commentary.
###The instruction to evaluate:
{instruction}
###Response to evaluate:
{answer}
{reference_block}###Score Rubrics:
{rubric}
###Feedback:
""",
]


def render_gpt5_pairwise_prompt(*, instruction: str, answer_a: str, answer_b: str, variant_id: int = 0) -> str:
    return _pick(GPT5_PAIRWISE_TEMPLATES, int(variant_id)).format(
        instruction=instruction,
        answer_a=answer_a,
        answer_b=answer_b,
    )


def render_prometheus_pairwise_prompt(
    *, instruction: str, answer_a: str, answer_b: str, rubric: str, variant_id: int = 0
) -> str:
    return _pick(PROMETHEUS_PAIRWISE_TASKS, int(variant_id)).format(
        instruction=instruction,
        answer_a=answer_a,
        answer_b=answer_b,
        rubric=rubric,
    )


def render_prometheus_direct_prompt(
    *, instruction: str, answer: str, rubric: str, reference_answer: Optional[str] = None, variant_id: int = 0
) -> str:
    if reference_answer and str(reference_answer).strip():
        reference_block = f"###Reference Answer (Score 5):\n{reference_answer}\n"
    else:
        reference_block = ""
    return _pick(PROMETHEUS_DIRECT_TASKS, int(variant_id)).format(
        instruction=instruction,
        answer=answer,
        rubric=rubric,
        reference_block=reference_block,
    )


def prometheus_pairwise_system(variant_id: int = 0) -> str:
    return _pick(PROMETHEUS_PAIRWISE_SYSTEMS, int(variant_id))


def prometheus_direct_system(variant_id: int = 0) -> str:
    return _pick(PROMETHEUS_DIRECT_SYSTEMS, int(variant_id))
