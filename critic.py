import json
import re
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from state import ResearchState


EVALUATION_WEIGHTS = {
    "evidence_support": 0.25,
    "rag_retrieval_quality": 0.15,
    "ieee_citations": 0.15,
    "research_completeness": 0.15,
    "technical_depth": 0.15,
    "academic_structure": 0.15,
}

APPROVAL_THRESHOLD = 0.75
DEFAULT_MAX_RETRIES = 3


def extract_response_text(response):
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


def parse_json_response(response_text):
    cleaned = response_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            return json.loads(cleaned[start:end + 1])
        raise ValueError("Critic returned an invalid JSON response.")


def normalize_score(value):
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))


def prepare_source_evidence(evidence_chunks):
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
    txt = str(state.get("uploaded_document_text", "")).strip()
    if not txt:
        return "No uploaded-document evidence was provided."
    return "ORIGINAL UPLOADED-DOCUMENT EVIDENCE:\n\n" + txt


def prepare_rag_statistics(state):
    academic_statistics = state.get("academic_rag_statistics", {}) or {}
    return {
        "papers_avg": state.get("papers_avg", 0.0),
        "chunks_avg": state.get("chunks_avg", 0.0),
        "paper_coverage": state.get("paper_coverage", 0.0),
        "quality_score": state.get("quality_score", 0.0),
        "academic_rag_statistics": academic_statistics,
    }


def calculate_rag_score(rag_statistics):
    quality_score = rag_statistics.get("quality_score", 0.0)
    return normalize_score(float(quality_score or 0.0) / 10.0)


def build_critic_prompt(
    report, academic_evidence, document_evidence, rag_statistics
):
    return f"""
Evaluate the following academic research report.

You are the Critic Agent of an AI Multi-Agent Research System.

Your responsibility is to evaluate the report using:
1. Original academic retrieval evidence.
2. Original uploaded-document evidence.
3. Existing Academic RAG retrieval statistics.

Do not rewrite the report yourself.
Identify problems and provide specific feedback for the Writer.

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

When identifying an issue, include: section, problematic_claim,
chunk_id, source, actual_evidence, explanation, suggested_correction, severity.

Severity: Critical / Major / Minor.
Do not fabricate evidence or chunk IDs.

{academic_evidence}

=========================================================
C. ORIGINAL UPLOADED-DOCUMENT EVIDENCE
=========================================================

{document_evidence}

=========================================================
D. COMPLETE WRITER REPORT
=========================================================

{report}

=========================================================
E. SCORING INSTRUCTIONS
=========================================================

For each criterion, provide a score between 0 and 1.
Provide a clear explanation for every criterion score.
Do not calculate or provide your own overall weighted score.

=========================================================
F. OUTPUT FORMAT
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
            "problematic_claim": "",
            "chunk_id": "",
            "source": "",
            "actual_evidence": "",
            "explanation": "",
            "suggested_correction": "",
            "severity": "Major"
        }}
    ],
    "overall_observations": "",
    "improvement_priorities": []
}}

Do not include Markdown fences or additional text.
"""


def create_critic_node(llm):

    def critic_agent_node(state: ResearchState) -> dict:
        print("\n========== CRITIC AGENT STARTED ==========")

        report = (
            state.get("report") or state.get("report_content") or ""
        )
        if not str(report).strip():
            return {
                "critic_quality_score": 0.0,
                "critic_evaluation": {},
                "critic_feedback": [],
                "critique": "Critic could not evaluate because the report is empty.",
                "report_approved": False,
                "current_agent": "critic_agent",
                "next_agent": "end",
                "workflow_status": "critic_error",
            }

        evidence_chunks = state.get("source_evidence_chunks", []) or []
        academic_evidence = prepare_source_evidence(evidence_chunks)
        document_evidence = prepare_document_evidence(state)
        rag_statistics = prepare_rag_statistics(state)
        rag_score = calculate_rag_score(rag_statistics)

        prompt = build_critic_prompt(
            report=report,
            academic_evidence=academic_evidence,
            document_evidence=document_evidence,
            rag_statistics=rag_statistics,
        )

        system_message = SystemMessage(content=(
            "You are a strict academic research report evaluation agent. "
            "Verify claims against the provided original academic and "
            "uploaded-document evidence. Never fabricate sources, chunk IDs, "
            "or bibliographic details. Return only valid JSON."
        ))
        human_message = HumanMessage(content=prompt)

        print("Critic is evaluating the report...")
        evaluation_valid = True

        try:
            response = llm.invoke([system_message, human_message])
            response_text = extract_response_text(response)
            evaluation = parse_json_response(response_text)
            criteria = evaluation.get("criteria", {})
            issues = evaluation.get("issues", [])

            if not isinstance(criteria, dict):
                raise ValueError("Critic criteria must be a JSON object.")
            if not isinstance(issues, list):
                raise ValueError("Critic issues must be a JSON list.")

            for criterion in EVALUATION_WEIGHTS.keys():
                if criterion not in criteria:
                    raise ValueError(f"Missing criterion: {criterion}")
                if not isinstance(criteria[criterion], dict):
                    raise ValueError(f"Invalid criterion structure: {criterion}")
                if "score" not in criteria[criterion]:
                    raise ValueError(f"Missing score for criterion: {criterion}")
                if "reason" not in criteria[criterion]:
                    raise ValueError(f"Missing reason for criterion: {criterion}")

            criterion_scores = {}
            for criterion in EVALUATION_WEIGHTS:
                if criterion == "rag_retrieval_quality":
                    criterion_scores[criterion] = rag_score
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
                    criterion_scores[criterion] = normalize_score(
                        criteria[criterion].get("score", 0.0)
                    )
                    criteria[criterion]["score"] = criterion_scores[criterion]

            overall_observations = str(
                evaluation.get("overall_observations", "")
            )
            improvement_priorities = evaluation.get(
                "improvement_priorities", []
            )
            if not isinstance(improvement_priorities, list):
                improvement_priorities = []

        except Exception as error:
            print(f"Critic evaluation failed: {error}")
            evaluation_valid = False
            evaluation = {
                "criteria": {},
                "issues": [],
                "overall_observations": (
                    "The Critic could not produce a valid structured "
                    "evaluation. The report was not approved."
                ),
                "improvement_priorities": [
                    "The structured evaluation failed."
                ],
            }
            issues = []
            criterion_scores = {c: 0.0 for c in EVALUATION_WEIGHTS}
            overall_observations = evaluation["overall_observations"]
            improvement_priorities = evaluation["improvement_priorities"]

        weighted_score = 0.0
        for criterion, weight in EVALUATION_WEIGHTS.items():
            weighted_score += criterion_scores[criterion] * weight
        weighted_score = round(weighted_score, 4)
        if not evaluation_valid:
            weighted_score = 0.0

        revision_count = state.get("revision_count", 0) or 0
        max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES) or DEFAULT_MAX_RETRIES

        # Option 2: strict approval — score above threshold AND zero issues
        report_approved = (
            evaluation_valid
            and weighted_score > APPROVAL_THRESHOLD
            and len(issues) == 0
        )

        if report_approved:
            next_agent = "end"
            workflow_status = "report_approved"
            critique = (
                "Report approved. "
                f"Critic score: {weighted_score:.4f}. "
                "No unresolved issues."
            )
        elif revision_count < max_retries:
            next_agent = "writer_agent"
            workflow_status = "revision_requested"
            critique = (
                f"Report requires revision. "
                f"Critic score: {weighted_score:.4f}. "
                f"Unresolved issues: {len(issues)}. "
                f"Revision {revision_count + 1} of {max_retries}."
            )
        else:
            next_agent = "end"
            workflow_status = "revision_limit_reached"
            critique = (
                f"Report did not meet approval threshold. "
                f"Critic score: {weighted_score:.4f}. "
                f"Unresolved issues: {len(issues)}. "
                f"Maximum of {max_retries} revisions reached."
            )

        evaluation["criterion_scores"] = criterion_scores
        evaluation["weights"] = EVALUATION_WEIGHTS
        evaluation["weighted_score"] = weighted_score
        evaluation["approval_threshold"] = APPROVAL_THRESHOLD
        evaluation["report_approved"] = report_approved
        evaluation["rag_statistics"] = rag_statistics
        evaluation["evidence_chunks_evaluated"] = len(evidence_chunks)
        evaluation["revision_count"] = revision_count
        evaluation["max_retries"] = max_retries
        evaluation["evaluation_valid"] = evaluation_valid

        critic_feedback = []
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            critic_feedback.append({
                "section": issue.get("section", ""),
                "problematic_claim": issue.get("problematic_claim", ""),
                "chunk_id": issue.get("chunk_id", ""),
                "source": issue.get("source", ""),
                "actual_evidence": issue.get("actual_evidence", ""),
                "explanation": issue.get("explanation", ""),
                "suggested_correction": issue.get("suggested_correction", ""),
                "severity": issue.get("severity", "Major"),
            })

        report_history = list(state.get("report_history", []) or [])
        report_history.append({
            "type": "critic_evaluation",
            "revision_count": revision_count,
            "critic_quality_score": weighted_score,
            "report_approved": report_approved,
            "critic_evaluation": evaluation,
            "critic_feedback": critic_feedback,
        })

        print("\n========== CRITIC EVALUATION ==========")
        for criterion, score in criterion_scores.items():
            print(f"{criterion}: {score:.4f} (weight: {EVALUATION_WEIGHTS[criterion]})")
        print(f"\nFinal Critic Score: {weighted_score:.4f}")
        print(f"Unresolved Issues: {len(issues)}")
        print(f"Report Approved: {report_approved}")
        print(f"Next Agent: {next_agent}")
        print("========== CRITIC AGENT FINISHED ==========\n")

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
                else "completed_below_quality_target"
                if workflow_status == "revision_limit_reached"
                else "revision_requested"
            ),
            "quality_target_met": report_approved,
        }

    return critic_agent_node