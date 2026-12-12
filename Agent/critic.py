
from Agent.node import AgentNode
import json
import re
import math
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from Agent.state import ResearchState


# Fixed weights keep report scores consistent across runs.
EVALUATION_WEIGHTS = {
    "evidence_support": 0.25,
    "rag_retrieval_quality": 0.15,
    "ieee_citations": 0.15,
    "research_completeness": 0.15,
    "technical_depth": 0.15,
    "academic_structure": 0.15,
}

# Require a minimum score before approving a report.
APPROVAL_THRESHOLD = 0.75
DEFAULT_MAX_RETRIES = 3
MAX_JSON_ATTEMPTS = 2

BLOCKING_SEVERITIES = {"critical", "major"}


def extract_response_text(response):
    # Handle different response formats before parsing.
    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(parts)

    return str(content)


def extract_json_object(text):
    # Find the full JSON object, including braces inside quoted strings.
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in critic response.")

    depth = 0
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        char = text[index]

        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        else:
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index + 1]

    raise ValueError("Critic returned an incomplete JSON object.")


def remove_trailing_commas(text):
    # Remove trailing commas without changing quoted text.
    result = []
    in_string = False
    escaped = False
    index = 0

    while index < len(text):
        char = text[index]

        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue

        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue

        if char == ",":
            lookahead = index + 1
            while lookahead < len(text) and text[lookahead].isspace():
                lookahead += 1
            if lookahead < len(text) and text[lookahead] in "}]":
                index += 1
                continue

        result.append(char)
        index += 1

    return "".join(result)


def parse_json_response(response_text):
    # Repair simple formatting issues but reject incomplete evaluations.
    cleaned = str(response_text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    json_text = extract_json_object(cleaned)

    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        repaired_text = remove_trailing_commas(json_text)
        try:
            return json.loads(repaired_text)
        except json.JSONDecodeError as error:
            raise ValueError(f"Critic returned invalid JSON: {error}") from error


def validate_evaluation(evaluation):
    # Require every score so incomplete reviews are not treated as valid.
    if not isinstance(evaluation, dict):
        raise ValueError("Critic evaluation must be a JSON object.")

    criteria = evaluation.get("criteria")
    issues = evaluation.get("issues", [])

    if not isinstance(criteria, dict):
        raise ValueError("Critic criteria must be a JSON object.")

    if not isinstance(issues, list):
        raise ValueError("Critic issues must be a JSON list.")

    for criterion in EVALUATION_WEIGHTS:
        if criterion not in criteria:
            raise ValueError(f"Missing criterion: {criterion}")

        criterion_data = criteria[criterion]
        if not isinstance(criterion_data, dict):
            raise ValueError(f"Invalid criterion structure: {criterion}")
        if "score" not in criterion_data:
            raise ValueError(f"Missing score for criterion: {criterion}")
        if "reason" not in criterion_data:
            raise ValueError(f"Missing reason for criterion: {criterion}")

        try:
            score = float(criterion_data["score"])
            if not math.isfinite(score):
                raise ValueError()
        except (TypeError, ValueError):
            raise ValueError(f"Invalid score for criterion: {criterion}")

    return criteria, issues


def normalize_score(value):
    # Keep scores between zero and one.
    try:
        score = float(value)
        if not math.isfinite(score):
            return 0.0
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))


def is_blocking(issue):
    # Block approval only for critical or major issues.
    if not isinstance(issue, dict):
        return False
    sev = str(issue.get("severity", "Major")).strip().lower()
    return sev in BLOCKING_SEVERITIES


def prepare_source_evidence(evidence_chunks):
    # Give the critic source text to check the report's claims.
    if not evidence_chunks:
        return "No original academic evidence chunks were provided."

    formatted = []
    for index, chunk in enumerate(evidence_chunks, start=1):
        if not isinstance(chunk, dict):
            continue
        content = chunk.get("content", "")
        metadata = chunk.get("metadata", {}) or {}
        pm = metadata.get("paper_metadata", {}) or {}
        formatted.append(f"""
ACADEMIC EVIDENCE CHUNK {index}

Chunk ID: {metadata.get('chunk_id', 'Unknown')}
Paper Title: {pm.get('title', 'Unknown paper')}
Authors: {pm.get('authors', [])}
Publication Year: {pm.get('year', 'Unknown')}
DOI: {pm.get('doi', 'Not available')}
Source URL: {metadata.get('source', 'Unknown')}

ORIGINAL CHUNK CONTENT:
{content}
""")
    return "\n".join(formatted)


def prepare_document_evidence(state):
    # Label uploaded text so it is distinct from research papers.
    txt = str(state.get("uploaded_document_text", "")).strip()
    if not txt:
        return "No uploaded-document evidence was provided."
    return "ORIGINAL UPLOADED-DOCUMENT EVIDENCE:\n\n" + txt


def prepare_rag_statistics(state):
    # Pass retrieval scores to the critic for evaluation.
    academic_statistics = state.get("academic_rag_statistics", {}) or {}
    return {
        "papers_avg": state.get("papers_avg", 0.0),
        "chunks_avg": state.get("chunks_avg", 0.0),
        "paper_coverage": state.get("paper_coverage", 0.0),
        "quality_score": state.get("quality_score", 0.0),
        "academic_rag_statistics": academic_statistics,
    }


def calculate_rag_score(rag_statistics):
    # Convert the retrieval score to the same zero-to-one scale as other scores.
    quality_score = rag_statistics.get("quality_score", 0.0)
    return normalize_score(float(quality_score or 0.0) / 10.0)


def build_critic_prompt(report, academic_evidence, document_evidence, rag_statistics):
    # Give the critic clear evidence, scoring, and feedback rules.
    return f"""
Evaluate the following academic research report.

You are the Critic Agent of an AI Multi-Agent Research System.

Your responsibility is to evaluate the report using:
1. Original academic retrieval evidence.
2. Original uploaded-document evidence.
3. Existing Academic RAG retrieval statistics.

Do not rewrite the report yourself.
Identify problems and provide PARAGRAPH-WISE, ACTIONABLE feedback for the Writer.

=========================================================
A. EVALUATION CRITERIA
=========================================================

1. Evidence Support and Factual Accuracy (25%)
2. RAG Retrieval Quality and Evidence Coverage (15%)
3. IEEE Citations and References (15%)
4. Research Coverage and Completeness (15%)
5. Technical Depth and Critical Analysis (15%)
6. Structure and Academic Writing (15%)

RAG statistics:
{json.dumps(rag_statistics, indent=2, default=str)}

=========================================================
B. ORIGINAL ACADEMIC RESEARCH EVIDENCE
=========================================================

Verify the Writer's academic claims against these original chunks.
Do not assume a claim is correct merely because the Writer included a citation.

=========================================================
PARAGRAPH-WISE FEEDBACK RULES
=========================================================

Each issue you raise MUST be tied to a specific paragraph of the
report so the Writer can make a surgical fix. For every issue,
fill in ALL of the following fields:

  section
      The heading or subsection where the issue appears.
      Example: "5.2 Qualitative Comparisons"

  paragraph_excerpt
      The EXACT verbatim text from the report containing the
      problem. Copy 1-3 sentences word for word. Do NOT paraphrase.
      This is how the Writer will find the paragraph.

  problematic_claim
      The specific assertion within paragraph_excerpt that is
      unsupported, wrong, or misrepresented.

  chunk_id / source / actual_evidence
      If the issue is evidence-related, give the chunk ID, the
      paper title, and what the chunk actually says.

  explanation
      One sentence: why the claim is wrong or unsupported.

  suggested_correction
      One sentence: how the paragraph should be fixed.

  suggested_rewrite
      The EXACT replacement paragraph or sentences the Writer
      should copy in place of paragraph_excerpt. This is what the
      Writer will use verbatim, so make it a complete, correct,
      evidence-supported replacement. If you cannot draft one,
      write "(no rewrite provided)" and rely on suggested_correction.

  severity
      Critical / Major / Minor

Rules:
- Do NOT fabricate chunk IDs, sources, or evidence.
- Do NOT quote text that does not appear in the report.
- Max 10 issues per pass. If more, prioritise Critical > Major > Minor.
- Reasoning must be ONE sentence per field.
- References are generated automatically by an upstream
  citation tool from OpenAlex metadata, not by the Writer.
  Never raise an issue about missing DOI, page numbers,
  issue numbers, volume, month, or IEEE formatting in a
  reference entry — the Writer cannot change these. Only
  flag a reference if it cites a paper that does not appear
  in Section C.

=========================================================
C. ORIGINAL ACADEMIC RESEARCH EVIDENCE
=========================================================

{academic_evidence}

=========================================================
D. ORIGINAL UPLOADED-DOCUMENT EVIDENCE
=========================================================

{document_evidence}

=========================================================
E. COMPLETE WRITER REPORT
=========================================================

{report}

=========================================================
F. SCORING INSTRUCTIONS
=========================================================

For each criterion, provide a score between 0 and 1.
Provide a clear explanation for every criterion score.
Do not calculate or provide your own overall weighted score.

=========================================================
G. OUTPUT FORMAT
=========================================================

Return ONLY valid JSON:
{{
    "criteria": {{
        "evidence_support": {{"score": 0.0, "reason": ""}},
        "rag_retrieval_quality": {{"score": 0.0, "reason": ""}},
        "ieee_citations": {{"score": 0.0, "reason": ""}},
        "research_completeness": {{"score": 0.0, "reason": ""}},
        "technical_depth": {{"score": 0.0, "reason": ""}},
        "academic_structure": {{"score": 0.0, "reason": ""}}
    }},
    "issues": [
        {{
            "section": "",
            "paragraph_excerpt": "",
            "problematic_claim": "",
            "chunk_id": "",
            "source": "",
            "actual_evidence": "",
            "explanation": "",
            "suggested_correction": "",
            "suggested_rewrite": "",
            "severity": "Major"
        }}
    ],
    "overall_observations": "",
    "improvement_priorities": []
}}

Do not include Markdown fences or additional text.
"""


# Create the report-review node using the configured language model.
class CriticAgent(AgentNode):
    def __init__(self, llm):
        super().__init__("critic", llm=llm)
    # Review reports and report when the evaluation cannot be completed.
    def __call__(self, state: ResearchState) -> dict:
        llm = self._dependencies["llm"]
        # Mark the start of the report review.
        print("\n========== CRITIC AGENT STARTED ==========")

        # Read the latest report, including the alternate state field used by older runs.
        report = state.get("report") or state.get("report_content") or ""

        # An empty report cannot be approved.
        if not str(report).strip():
            # Return a failed evaluation while preserving the report's availability.
            return {
                "critic_quality_score": 0.0,
                "critic_evaluation": {},
                "critic_feedback": [],
                "critique": "Critic could not evaluate because the report is empty.",
                "report_approved": False,
                "current_agent": "critic_agent",
                "next_agent": "end",
                "workflow_status": "critic_error",
                "report_available": True,
                "report_status": "critic_error",
                "quality_target_met": False,
            }

        # Load the evidence and retrieval scores that will ground the review.
        evidence_chunks = state.get("source_evidence_chunks", []) or []
        # Format academic chunks for claim checking.
        academic_evidence = prepare_source_evidence(evidence_chunks)
        # Format uploaded text separately from scholarly evidence.
        document_evidence = prepare_document_evidence(state)
        # Collect retrieval statistics for scoring.
        rag_statistics = prepare_rag_statistics(state)
        # Convert retrieval quality to the same scale used by other criteria.
        rag_score = calculate_rag_score(rag_statistics)

        # Build the full review request from the report and its evidence.
        prompt = build_critic_prompt(
            report=report,
            academic_evidence=academic_evidence,
            document_evidence=document_evidence,
            rag_statistics=rag_statistics,
        )

        # Set system-level rules so the model returns evidence-based structured feedback.
        system_message = SystemMessage(content=(
            "You are a strict academic research report evaluation agent. "
            "Verify claims against the provided original academic and "
            "uploaded-document evidence. Never fabricate sources, chunk IDs, "
            "or bibliographic details. For each issue, include the EXACT "
            "paragraph text (paragraph_excerpt) from the report and a "
            "suggested_rewrite the writer can use verbatim. Return only "
            "valid JSON."
        ))

        # Put report-specific criteria and evidence into the human message.
        human_message = HumanMessage(content=prompt)

        # Log that model-based review is starting.
        print("Critic is evaluating the report...")

        # Initialize review outputs so failed attempts cannot leave stale values.
        evaluation_valid = False
        # Reserve a place for the parsed evaluation.
        evaluation = None
        # Initialize criteria so it is defined before any successful retry.
        criteria = {}
        # Start with no issues until a valid response is parsed.
        issues = []
        # Collect normalized criterion scores here.
        criterion_scores = {}
        # Keep general observations empty until evaluation succeeds.
        overall_observations = ""
        # Keep improvement priorities empty until evaluation succeeds.
        improvement_priorities = []

        # Keep the last parsing error and response for a possible repair attempt.
        last_error = None
        # Keep the last model response for the repair attempt.
        previous_response = ""

        # Retry once if the response is not valid JSON.
        for attempt in range(1, MAX_JSON_ATTEMPTS + 1):
            # Handle failures from the following operation.
            try:
                # Use the original prompt on the first attempt.
                if attempt == 1:
                    # Send the original review prompt on the first attempt.
                    messages = [system_message, human_message]
                else:
                    # Tell the model how its previous response failed validation.
                    print(
                        "\nCritic JSON formatting failed. "
                        "Requesting corrected JSON response..."
                    )
                    # Ask for corrected JSON without changing the report or evidence.
                    repair_message = HumanMessage(content=f"""
Your previous response could not be parsed or did not
contain all required evaluation fields.

Return a corrected evaluation in the exact JSON structure
requested in the original evaluation prompt.

Important:
- Return ONLY valid JSON.
- Use double quotes for all JSON keys and strings.
- Do not include Markdown fences.
- Do not omit any of the six evaluation criteria.
- Every criterion must contain a numeric score and reason.
- Keep the issues field as a JSON list.
- Every issue must include paragraph_excerpt and suggested_rewrite.
- Do not invent evidence or sources.
- Evaluate the same report using the original instructions.

Your previous response:
{previous_response}

Parsing/validation error:
{last_error}
""")
                    # Include prior context so the correction stays tied to the same review.
                    messages = [system_message, human_message, repair_message]

                # Request an evaluation from the language model.
                response = llm.invoke(messages)
                # Convert the provider response to text for JSON parsing.
                response_text = extract_response_text(response)
                # Save the response in case a repair prompt is needed.
                previous_response = response_text

                # Parse and validate the returned scores and issues.
                parsed_evaluation = parse_json_response(response_text)
                # Check that all required evaluation fields are present.
                parsed_criteria, parsed_issues = validate_evaluation(parsed_evaluation)

                # Save the validated parts for scoring and routing.
                evaluation = parsed_evaluation
                # Keep criterion details for score normalization.
                criteria = parsed_criteria
                # Keep issue details for approval and writer feedback.
                issues = parsed_issues
                # Mark success and stop retrying after validation passes.
                evaluation_valid = True

                # Confirm that evaluation passed JSON and field validation.
                print(f"Critic evaluation successfully parsed on attempt {attempt}.")
                # Stop this loop when no further result is available.
                break

            except Exception as error:
                # Save the failure so the next attempt can request a correction.
                last_error = str(error)
                # Report why this model response could not be used.
                print(f"Critic evaluation attempt {attempt} failed: {last_error}")

        # Use the app's calculated retrieval score for consistency.
        if evaluation_valid:
            # Normalize each criterion and override retrieval quality with its measured score.
            for criterion in EVALUATION_WEIGHTS:
                # Use the measured RAG score instead of the model's estimate.
                if criterion == "rag_retrieval_quality":
                    # Use RAG's deterministic metric instead of the model's estimate.
                    criterion_scores[criterion] = rag_score
                    # Explain the source of the replacement score in stored evaluation data.
                    criteria[criterion] = {
                        "score": rag_score,
                        "reason": (
                            "Deterministically calculated from the existing "
                            "Academic RAG quality score "
                            f"({rag_statistics.get('quality_score', 0.0)}) "
                            "using quality_score / 10."
                        ),
                    }
                else:
                    # Clamp model scores before they affect overall approval.
                    criterion_scores[criterion] = normalize_score(
                        criteria[criterion].get("score", 0.0)
                    )
                    # Store the normalized score in both score records.
                    criteria[criterion]["score"] = criterion_scores[criterion]

            # Save the model's general observations and priorities when valid.
            overall_observations = str(evaluation.get("overall_observations", "")) # type: ignore
            # Read improvement priorities from the valid response.
            improvement_priorities = evaluation.get("improvement_priorities", []) # type: ignore
            # Discard malformed priorities rather than passing them to the writer.
            if not isinstance(improvement_priorities, list):
                # Use an empty list when the model returns priorities in the wrong shape.
                improvement_priorities = []
        else:
            # Log that no valid structured evaluation was produced.
            print("\nCRITIC ERROR: Structured evaluation failed after all attempts.")

            # Preserve a clear error result rather than treating failure as a low score.
            evaluation = {
                "criteria": {},
                "issues": [],
                "overall_observations": (
                    "The Critic could not produce a valid structured "
                    "evaluation after retrying. The report has not been "
                    "evaluated and must not be treated as a zero-quality report."
                ),
                "improvement_priorities": [
                    "Retry the critic evaluation because structured JSON "
                    "generation failed."
                ],
                "evaluation_error": str(last_error),
            }
            # Clear issue data and mark every score as unavailable/zero for output.
            issues = []
            # Set every criterion score to zero because no valid scores were returned.
            criterion_scores = {c: 0.0 for c in EVALUATION_WEIGHTS}
            # Keep the failure explanation for the final review state.
            overall_observations = evaluation["overall_observations"]
            # Keep the retry suggestion for display.
            improvement_priorities = evaluation["improvement_priorities"]

        # Do not score an invalid evaluation.
        # Start at zero and compute a weighted score only for valid evaluations.
        weighted_score = 0.0
        # Calculate a weighted score only when evaluation data is valid.
        if evaluation_valid:
            # Apply each configured criterion weight.
            for criterion, weight in EVALUATION_WEIGHTS.items():
                # Update weighted_score with the current result.
                weighted_score += criterion_scores[criterion] * weight
            # Round the stored score for stable display and comparison.
            weighted_score = round(weighted_score, 4)

        # Read the current revision count and allowed retry limit.
        revision_count = state.get("revision_count", 0) or 0
        # Read the maximum number of revisions allowed for this report.
        max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES) or DEFAULT_MAX_RETRIES

        # Separate issues that block approval from minor suggestions.
        blocking_issues = [i for i in issues if is_blocking(i)]
        # Keep minor issues separate because they do not block approval.
        non_blocking_issues = [i for i in issues if not is_blocking(i)]

        # Approve only if the score is high enough and no major issues remain.
        # Require a valid evaluation, sufficient score, and no blocking issues.
        report_approved = (
            evaluation_valid
            and weighted_score > APPROVAL_THRESHOLD
            and len(blocking_issues) == 0
        )

        # Choose whether the report needs revision, is approved, or failed evaluation.
        if not evaluation_valid:
            # End because retrying a report requires a valid critique.
            next_agent = "end"
            # Mark the workflow failed because review data could not be parsed.
            workflow_status = "critic_error"
            # Explain that the report was preserved but not evaluated.
            critique = (
                "Critic evaluation failed because the LLM did not return "
                "valid structured JSON after retrying. The report was "
                "preserved but was not evaluated or approved."
            )
        # Finish when the report passes the score and issue checks.
        elif report_approved:
            # End the workflow when the report passes review.
            next_agent = "end"
            # Mark the report approved for downstream display.
            workflow_status = "report_approved"
            # Summarize the score and remaining minor issues.
            critique = (
                "Report approved. "
                f"Critic score: {weighted_score:.4f}. "
                f"Blocking issues: {len(blocking_issues)}. "
                f"Minor issues noted: {len(non_blocking_issues)}."
            )
        # Request another draft while revision attempts remain.
        elif revision_count < max_retries:
            # Return the report to the writer while revisions remain.
            next_agent = "writer_agent"
            # Mark the report as needing revision.
            workflow_status = "revision_requested"
            # Explain why the writer must revise the report.
            critique = (
                "Report requires revision. "
                f"Critic score: {weighted_score:.4f}. "
                f"Blocking issues: {len(blocking_issues)}. "
                f"Revision {revision_count + 1} of {max_retries}."
            )
        else:
            # Stop after the revision limit even when quality is still low.
            next_agent = "end"
            # Mark that the report reached its revision limit.
            workflow_status = "revision_limit_reached"
            # Explain why no further revision will be requested.
            critique = (
                "Report did not meet approval threshold. "
                f"Critic score: {weighted_score:.4f}. "
                f"Blocking issues: {len(blocking_issues)}. "
                f"Maximum of {max_retries} revisions reached."
            )

        # Ensure failed or malformed evaluations can safely receive output metadata.
        if not isinstance(evaluation, dict):
            evaluation = {}
        # Store scoring details so the UI and later workflow steps can explain the result.
        evaluation["criterion_scores"] = criterion_scores
        # Store the weights used to calculate the overall score.
        evaluation["weights"] = EVALUATION_WEIGHTS
        # Store the calculated overall score.
        evaluation["weighted_score"] = weighted_score
        # Store the score required for approval.
        evaluation["approval_threshold"] = APPROVAL_THRESHOLD
        # Store whether the report passed review.
        evaluation["report_approved"] = report_approved
        # Include the retrieval metrics used in review.
        evaluation["rag_statistics"] = rag_statistics
        # Record how many original chunks were used to check the report.
        evaluation["evidence_chunks_evaluated"] = len(evidence_chunks)
        # Record the current report revision number.
        evaluation["revision_count"] = revision_count
        # Record the maximum allowed revisions.
        evaluation["max_retries"] = max_retries
        # Record whether the model response passed validation.
        evaluation["evaluation_valid"] = evaluation_valid
        # Record the number of issues that block approval.
        evaluation["blocking_issue_count"] = len(blocking_issues)
        # Record the number of minor issues.
        evaluation["non_blocking_issue_count"] = len(non_blocking_issues)

        # Pass structured feedback to the writer for targeted revisions.
        # Initialize the feedback shape expected by the writer.
        critic_feedback = []
        # Convert valid issues to the fields expected by the writer.
        for issue in issues:
            # Ignore malformed entries that cannot guide a revision.
            if not isinstance(issue, dict):
                # Skip this item and continue with the next one.
                continue
            # Copy supported fields rather than passing arbitrary model output.
            critic_feedback.append({
                "section": issue.get("section", ""),
                "paragraph_excerpt": issue.get("paragraph_excerpt", ""),
                "problematic_claim": issue.get("problematic_claim", ""),
                "chunk_id": issue.get("chunk_id", ""),
                "source": issue.get("source", ""),
                "actual_evidence": issue.get("actual_evidence", ""),
                "explanation": issue.get("explanation", ""),
                "suggested_correction": issue.get("suggested_correction", ""),
                "suggested_rewrite": issue.get("suggested_rewrite", ""),
                "severity": issue.get("severity", "Major"),
            })

        # Preserve previous report history before adding this review.
        report_history = list(state.get("report_history", []) or [])
        # Save the evaluation alongside the corresponding revision count.
        report_history.append({
            "type": "critic_evaluation",
            "revision_count": revision_count,
            "critic_quality_score": weighted_score,
            "report_approved": report_approved,
            "critic_evaluation": evaluation,
            "critic_feedback": critic_feedback,
        })

        # Print criterion scores to support local debugging.
        print("\n========== CRITIC EVALUATION ==========")
        # Print each criterion score beside its configured weight.
        for criterion, score in criterion_scores.items():
            # Show the score and weight used in the final calculation.
            print(f"{criterion}: {score:.4f} (weight: {EVALUATION_WEIGHTS[criterion]})")

        # Distinguish a computed score from an invalid evaluation.
        if evaluation_valid:
            # Show the weighted score when evaluation succeeded.
            print(f"\nFinal Critic Score: {weighted_score:.4f}")
        else:
            # Make clear that invalid evaluation did not produce a score.
            print("\nFinal Critic Score: NOT EVALUATED")

        # Log issue counts and the chosen next agent.
        print(f"Blocking Issues (Critical/Major): {len(blocking_issues)}")
        # Show how many minor issues remain.
        print(f"Non-blocking Issues (Minor): {len(non_blocking_issues)}")
        # Show whether the evaluation passed validation.
        print(f"Evaluation Valid: {evaluation_valid}")
        # Show whether the report passed the approval checks.
        print(f"Report Approved: {report_approved}")
        # Show which agent will run after review.
        print(f"Next Agent: {next_agent}")
        # Mark the end of the critic log section.
        print("========== CRITIC AGENT FINISHED ==========\n")

        # Return the review, feedback, and next workflow state.
        return {
            "critic_quality_score": weighted_score,
            "critic_evaluation": evaluation,
            "critic_feedback": critic_feedback,
            "critique": critique,
            "report_approved": report_approved,
            "revision_count": revision_count,
            "max_retries": max_retries,
            "report_history": report_history,
            "current_agent": "critic_agent",
            "next_agent": next_agent,
            "workflow_status": workflow_status,
            "report_available": True,
            "report_status": (
                "approved"
                if report_approved
                else "critic_error"
                if not evaluation_valid
                else "completed_below_quality_target"
                if workflow_status == "revision_limit_reached"
                else "revision_requested"
            ),
            "quality_target_met": report_approved,
        }

def create_critic_node(llm):
    return CriticAgent(llm)