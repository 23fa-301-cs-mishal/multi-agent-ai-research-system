
from Agent.node import AgentNode, PauseController
import json
import re
import math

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


class CriticAgent(AgentNode):
    def prepare_review_context(self, state):
        # Prepare the evidence and retrieval data used throughout the review.
        evidence_chunks = state.get("source_evidence_chunks", []) or []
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
        academic_evidence = (
            "\n".join(formatted)
            if evidence_chunks
            else "No original academic evidence chunks were provided."
        )

        txt = str(state.get("uploaded_document_text", "")).strip()
        document_evidence = (
            "ORIGINAL UPLOADED-DOCUMENT EVIDENCE:\n\n" + txt
            if txt
            else "No uploaded-document evidence was provided."
        )
        academic_statistics = state.get("academic_rag_statistics", {}) or {}
        rag_statistics = {
            "papers_avg": state.get("papers_avg", 0.0),
            "chunks_avg": state.get("chunks_avg", 0.0),
            "paper_coverage": state.get("paper_coverage", 0.0),
            "quality_score": state.get("quality_score", 0.0),
            "academic_rag_statistics": academic_statistics,
        }
        quality_score = rag_statistics.get("quality_score", 0.0)
        rag_score = float(quality_score or 0.0) / 10.0
        if not math.isfinite(rag_score):
            rag_score = 0.0
        rag_score = max(0.0, min(1.0, rag_score))

        return (
            evidence_chunks,
            academic_evidence,
            document_evidence,
            rag_statistics,
            rag_score,
        )

    def parse_and_validate_evaluation(self, response_text):
        # Parse one model response and validate it before scoring.
        cleaned = str(response_text).strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        start = cleaned.find("{")
        if start == -1:
            raise ValueError("No JSON object found in critic response.")

        depth = 0
        in_string = False
        escaped = False
        end = None
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break

        if end is None:
            raise ValueError("Critic returned an incomplete JSON object.")

        json_text = cleaned[start:end]
        try:
            evaluation = json.loads(json_text)
        except json.JSONDecodeError:
            # Repair trailing commas without changing quoted text.
            repaired = []
            in_string = False
            escaped = False
            index = 0
            while index < len(json_text):
                char = json_text[index]
                if in_string:
                    repaired.append(char)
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
                    repaired.append(char)
                    index += 1
                    continue

                if char == ",":
                    lookahead = index + 1
                    while lookahead < len(json_text) and json_text[lookahead].isspace():
                        lookahead += 1
                    if lookahead < len(json_text) and json_text[lookahead] in "}]":
                        index += 1
                        continue

                repaired.append(char)
                index += 1

            try:
                evaluation = json.loads("".join(repaired))
            except json.JSONDecodeError as error:
                raise ValueError(f"Critic returned invalid JSON: {error}") from error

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

        return evaluation, criteria, issues

    def build_critic_prompt(
        self, report, academic_evidence, document_evidence, rag_statistics
    ):
        return f"""\
Evaluate the report using the criteria and evidence below. Do not rewrite it; give the Writer paragraph-specific, actionable feedback.

A. EVALUATION CRITERIA
1. Evidence Support and Factual Accuracy (25%)
2. RAG Retrieval Quality and Evidence Coverage (15%)
3. IEEE Citations and References (15%)
4. Research Coverage and Completeness (15%)
5. Technical Depth and Critical Analysis (15%)
6. Structure and Academic Writing (15%)

RAG statistics:
{json.dumps(rag_statistics, indent=2, default=str)}

B. ISSUE REQUIREMENTS
Every issue must refer to a specific report paragraph and include:
- section: the relevant heading or subsection.
- paragraph_excerpt: the exact 1-3 sentences containing the problem; do not paraphrase.
- problematic_claim: the unsupported, incorrect, or misrepresented claim in that excerpt.
- chunk_id, source, actual_evidence: for evidence-related issues, identify the source chunk, paper title, and relevant evidence.
- explanation: one sentence explaining the problem.
- suggested_correction: one sentence describing how to fix it.
- suggested_rewrite: a complete, evidence-supported replacement paragraph. If none can be provided, use "(no rewrite provided)".
- severity: Critical, Major, or Minor.

Rules:
- Do not invent evidence, sources, or chunk IDs, and do not quote text absent from the report.
- Return at most 10 issues, prioritizing Critical over Major over Minor.
- Keep each reasoning field to one sentence.
- References come from OpenAlex metadata, not the Writer. Do not flag missing DOI, page, issue, volume, month, or IEEE formatting details. Only flag a reference that cites a paper absent from the provided academic evidence.
- Check academic claims against the evidence; a citation alone does not establish that a claim is correct.

C. ORIGINAL ACADEMIC RESEARCH EVIDENCE
{academic_evidence}

D. ORIGINAL UPLOADED-DOCUMENT EVIDENCE
{document_evidence}

E. COMPLETE WRITER REPORT
{report}

F. SCORING
Score each criterion from 0 to 1 and explain each score. Do not calculate an overall weighted score.

G. REQUIRED JSON
Return only valid JSON, with no Markdown fences or additional text:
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
"""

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

        # Prepare evidence and retrieval data in one coherent review context.
        (
            evidence_chunks,
            academic_evidence,
            document_evidence,
            rag_statistics,
            rag_score,
        ) = self.prepare_review_context(state)

        # Build the full review request from the report and its evidence.
        prompt = self.build_critic_prompt(
            report=report,
            academic_evidence=academic_evidence,
            document_evidence=document_evidence,
            rag_statistics=rag_statistics,
        )

        # Keep the role here; the user prompt contains the rubric and schema.
        system_message = SystemMessage(content=(
            "You are the Critic Agent for an academic research system. "
            "Follow the evaluation criteria and JSON schema in the user message."
        ))

        # Put report-specific criteria and evidence into the human message.
        human_message = HumanMessage(content=prompt)

        # Log that model-based review is starting.
        print("Critic is evaluating the report...")

        # Initialize review outputs so failed attempts cannot leave stale values.
        evaluation_valid = False
        # Keep a dictionary available until parsing succeeds or the error shape is built.
        evaluation = {}
        # Initialize criteria so it is defined before any successful retry.
        criteria = {}
        # Start with no issues until a valid response is parsed.
        issues = []
        # Collect normalized criterion scores here.
        criterion_scores = {}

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
                    repair_message = HumanMessage(content=f"""\
The previous response was invalid: {last_error}
Correct it to follow the original prompt's JSON schema and instructions.
Return only valid JSON with all six criteria and an issues list.

Previous response:
{previous_response}""")
                    # Include prior context so the correction stays tied to the same review.
                    messages = [system_message, human_message, repair_message]

                # Request an evaluation from the language model.
                response = PauseController.invoke_llm_with_pause(
                    llm, messages
                )
                # Convert the provider response to text before parsing.
                content = getattr(response, "content", response)
                if isinstance(content, str):
                    response_text = content
                elif isinstance(content, list):
                    response_text = "\n".join(
                        str(item.get("text", "")) if isinstance(item, dict)
                        else str(item)
                        for item in content
                    )
                else:
                    response_text = str(content)
                # Save the response in case a repair prompt is needed.
                previous_response = response_text

                # Parse and validate the returned scores and issues together.
                parsed_evaluation, parsed_criteria, parsed_issues = (
                    self.parse_and_validate_evaluation(response_text)
                )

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
                    criterion_scores[criterion] = max(
                        0.0,
                        min(1.0, float(criteria[criterion].get("score", 0.0))),
                    )
                    # Store the normalized score in both score records.
                    criteria[criterion]["score"] = criterion_scores[criterion]

            # Keep optional model output fields in the returned evaluation shape.
            evaluation["overall_observations"] = str(
                evaluation.get("overall_observations", "")
            )
            improvement_priorities = evaluation.get("improvement_priorities", [])
            evaluation["improvement_priorities"] = (
                improvement_priorities
                if isinstance(improvement_priorities, list)
                else []
            )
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

        # Partition issues once so blocking checks stay in the review flow.
        blocking_issues = []
        non_blocking_issues = []
        for issue in issues:
            severity = (
                str(issue.get("severity", "Major")).strip().lower()
                if isinstance(issue, dict)
                else ""
            )
            if severity in BLOCKING_SEVERITIES:
                blocking_issues.append(issue)
            else:
                non_blocking_issues.append(issue)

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