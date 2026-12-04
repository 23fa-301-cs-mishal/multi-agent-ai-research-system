from typing import Any
import json
import re

from langchain_core.messages import SystemMessage, HumanMessage

from state import ResearchState
from agent_tools import citation_maker


def extract_paper_metadata(state):
    papers = []
    seen_papers = set()

    def add_paper(paper):
        if not isinstance(paper, dict):
            return
        metadata = paper.get("paper_metadata")
        if not isinstance(metadata, dict):
            metadata = paper.get("metadata")
        if not isinstance(metadata, dict):
            metadata = paper
        if not isinstance(metadata, dict):
            return
        title = str(metadata.get("title", "")).strip()
        if not title:
            return
        doi = str(metadata.get("doi", "")).strip().lower()
        openalex_id = str(metadata.get("openalex_id", "")).strip()
        extraction_url = str(metadata.get("extraction_pdf_url", "")).strip()
        identity = doi or openalex_id or extraction_url or title.lower()
        if identity in seen_papers:
            return
        seen_papers.add(identity)
        papers.append(metadata)

    for chunk in state.get("retrieved_chunks", []) or []:
        if not isinstance(chunk, dict):
            continue
        metadata = chunk.get("metadata", {})
        if isinstance(metadata, dict):
            add_paper(metadata.get("paper_metadata"))

    for paper in state.get("selected_papers", []) or []:
        add_paper(paper)
    for paper in state.get("processed_papers", []) or []:
        add_paper(paper)

    return papers


def prepare_research_evidence(state, papers):
    paper_number_map = {}
    for index, paper in enumerate(papers, start=1):
        title = str(paper.get("title", "")).strip()
        if title:
            paper_number_map[title.lower()] = index

    evidence = []
    for index, chunk in enumerate(
        state.get("retrieved_chunks", []) or [], start=1
    ):
        if not isinstance(chunk, dict):
            continue
        content = str(chunk.get("content", "")).strip()
        if not content:
            continue
        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        pm = metadata.get("paper_metadata", {})
        if not isinstance(pm, dict):
            pm = {}
        title = str(pm.get("title", "Unknown Paper")).strip()
        year = pm.get("year", "Unknown")
        chunk_id = metadata.get("chunk_id", "Unknown")
        citation_number = paper_number_map.get(title.lower())
        source_label = (
            f"[{citation_number}]" if citation_number else "[Unmapped source]"
        )
        evidence.append(f"""
EVIDENCE CHUNK {index}

Chunk ID: {chunk_id}
Source: {source_label}
Paper Title: {title}
Publication Year: {year}
Source URL: {metadata.get('source', 'Not available')}

Content:
{content}
""")
    return "\n\n".join(evidence)


WRITER_SYSTEM_PROMPT = """
You are the WRITER AGENT of an AI Multi-Agent Research System.

Your responsibility is to produce a detailed academic research report
using the original research question, retrieved academic evidence,
uploaded-document evidence, paper metadata, and supplied IEEE references.

CORE REQUIREMENTS:

1. Write a detailed, formal, objective, analytical academic report.
2. Explain concepts thoroughly and connect findings across papers.
3. Compare research methods, results, contributions, and limitations.
4. Distinguish established findings from interpretations, research gaps, and recommendations.
5. Never invent papers, authors, years, results, statistics, DOI numbers, citations, or references.
6. If evidence is insufficient, clearly state the limitation.
7. Do not claim experiments were conducted unless the evidence describes those experiments.
8. Keep uploaded-document evidence distinct from academic evidence.
9. Use both sources when relevant to the research question.
10. Do not treat uploaded documents as academic papers or assign them IEEE citation numbers.

REPORT STRUCTURE:

Begin with a meaningful research title.

## Abstract
## Keywords
## 1. Introduction
## 2. Background and Theoretical Foundations
## 3. Literature Review
## 4. Research Methodology
## 5. Results and Findings
## 6. Discussion
## 7. Research Gaps and Recommendations
## 8. Conclusion
## References

IEEE CITATION REQUIREMENTS:

1. Use numbered citations [1], [2], [3].
2. Citation numbers must match the supplied reference list.
3. Reuse the same citation number for the same paper.
4. Never invent citation numbers or references.
5. Cite factual claims and research findings appropriately.
6. Do not cite uploaded-document evidence as an academic paper.
7. Do not add references that are not supplied.

DIAGRAMS AND FORMATTING:

Use diagrams where they genuinely help.
Use Markdown code blocks for plain-text diagrams.

FINAL OUTPUT:

Return the complete report in Markdown.
Do not return an outline.
Return the complete report, including IEEE references.
"""


def create_writer_node(llm):

    def writer_agent_node(state: ResearchState) -> dict:
        print("\n========== WRITER AGENT STARTED ==========")

        query = (
            state.get("original_query") or state.get("query")
            or state.get("user_message") or ""
        ).strip()
        if not query:
            return {
                "error": "Writer Agent could not find the original research query.",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        retrieved_context = str(state.get("retrieved_context", "")).strip()
        retrieved_chunks = state.get("retrieved_chunks", []) or []
        document_evidence = str(state.get("uploaded_document_text", "")).strip()
        combined_context = str(state.get("combined_evidence_context", "")).strip()

        if not retrieved_chunks and not retrieved_context:
            return {
                "error": "Writer Agent received no retrieved academic evidence.",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        papers = extract_paper_metadata(state)
        if not papers:
            return {
                "error": "Writer Agent could not identify paper metadata.",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        try:
            citation_result = citation_maker.invoke({"papers": papers})
            ieee_references = str(citation_result).strip()
            if not ieee_references:
                raise ValueError("Citation tool returned empty list.")
        except Exception as error:
            return {
                "error": f"IEEE citation generation failed: {error}",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        academic_evidence = prepare_research_evidence(state=state, papers=papers)
        if not academic_evidence:
            academic_evidence = retrieved_context
        if not academic_evidence.strip():
            return {
                "error": "Writer Agent could not prepare academic evidence.",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        previous_report = str(state.get("report", "")).strip()
        critique = str(state.get("critique", "")).strip()
        critic_feedback = state.get("critic_feedback", []) or []
        current_revision_count = state.get("revision_count", 0) or 0
        workflow_status = state.get("workflow_status", "")

        is_revision = bool(
            previous_report and workflow_status == "revision_requested"
        )

        if is_revision:
            revision_count = current_revision_count + 1
        else:
            revision_count = current_revision_count

        max_retries = state.get("max_retries", 3) or 3

        paper_index = []
        for index, paper in enumerate(papers, start=1):
            paper_index.append({
                "citation_number": index,
                "title": paper.get("title", "Unknown"),
                "authors": paper.get("authors", []),
                "year": paper.get("year", "Unknown"),
                "doi": paper.get("doi", ""),
            })

        if is_revision:
            formatted_feedback = json.dumps(
                critic_feedback, indent=2, ensure_ascii=False, default=str
            )
            if not critic_feedback:
                formatted_feedback = (
                    "No individual issue objects were supplied. "
                    "Use the general Critic explanation below."
                )

            task_instruction = f"""
REVISION TASK — MANDATORY COMPLIANCE

This is revision {revision_count} of {max_retries}.

You MUST resolve EVERY issue listed by the Critic in Section 9.

If the revised report still contains ANY of those issues, it will be
REJECTED and sent back again. Do not leave any issue unresolved.

For each issue:

1. Unsupported factual claim: REMOVE it, or REPLACE it with a claim
   the supplied evidence directly supports.
2. Citation / reference problem: fix the citation, or remove the
   reference entirely. Never invent sources.
3. Missing required content: add it using ONLY the supplied evidence.
4. Methodological / structural issue: correct the affected section.
5. Inaccurate technical detail: correct it using supplied evidence.

If you cannot resolve an issue with the supplied evidence, delete the
problematic claim entirely. An honest omission is better than an
unresolved inaccuracy.

Preserve everything that was already correct. Do not introduce new
issues while fixing existing ones.

Return the COMPLETE revised report.
"""

        else:
            formatted_feedback = "No Critic feedback is available. Initial report."
            task_instruction = """
INITIAL REPORT GENERATION TASK

Create the first complete research report using the original
research question and all relevant retrieved evidence.
Follow the complete academic report structure.
"""

        human_prompt = f"""
{task_instruction}

=========================================================
1. ORIGINAL RESEARCH QUESTION
=========================================================

{query}

=========================================================
2. RETRIEVED ACADEMIC EVIDENCE
=========================================================

{academic_evidence}

=========================================================
3. UPLOADED-DOCUMENT EVIDENCE
=========================================================

{document_evidence if document_evidence else "No uploaded-document evidence was retrieved."}

=========================================================
4. COMBINED EVIDENCE CONTEXT
=========================================================

{combined_context if combined_context else "No separately prepared combined context."}

=========================================================
5. AVAILABLE PAPER NUMBERING
=========================================================

{json.dumps(paper_index, indent=2, default=str)}

=========================================================
6. IEEE REFERENCES
=========================================================

Copy these references into the final References section.
Do not change their numbering or invent additional entries.

{ieee_references}

=========================================================
7. PREVIOUS REPORT
=========================================================

{previous_report if is_revision else "No previous report. Initial generation."}

=========================================================
8. CRITIC'S GENERAL EXPLANATION
=========================================================

{critique if is_revision else "No critique is available."}

=========================================================
9. CRITIC'S SPECIFIC FEEDBACK
=========================================================

{formatted_feedback}

=========================================================
FINAL INSTRUCTIONS
=========================================================

Generate the complete academic report in Markdown.

Use both academic and uploaded-document evidence when relevant.
Keep their sources distinct.
Ensure IEEE in-text citation numbers match the reference list.
Address the Critic's feedback during revisions.

Return the complete report only.
"""

        try:
            response = llm.invoke([
                SystemMessage(content=WRITER_SYSTEM_PROMPT),
                HumanMessage(content=human_prompt),
            ])
            report = str(response.content).strip()
            if not report:
                raise ValueError("Writer LLM returned an empty report.")
        except Exception as error:
            return {
                "error": f"Writer Agent report generation failed: {error}",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        references_heading = re.search(
            r"(?im)^#{1,6}\s*references\s*$", report
        )
        if not references_heading:
            report += "\n\n## References\n\n" + ieee_references

        citation_records = []
        for index, paper in enumerate(papers, start=1):
            citation_records.append({
                "citation_number": index,
                "title": paper.get("title", ""),
                "authors": paper.get("authors", []),
                "year": paper.get("year"),
                "doi": paper.get("doi", ""),
            })

        source_evidence_chunks = (
            state.get("source_evidence_chunks") or retrieved_chunks
        )

        report_history = list(state.get("report_history", []) or [])
        report_history.append({
            "type": "writer_report",
            "revision_count": revision_count,
            "report": report,
            "citations": citation_records,
            "references": papers,
        })

        print(f"Writer report generated. Revision count: {revision_count}")

        return {
            "report": report,
            "report_content": report,
            "answer": "",
            "citations": citation_records,
            "references": papers,
            "revision_count": revision_count,
            "max_retries": max_retries,
            "report_history": report_history,
            "source_evidence_chunks": source_evidence_chunks,
            "current_agent": "writer_agent",
            "next_agent": "critic_agent",
            "workflow_status": "report_generated",
            "report_available": True,
            "report_status": "generated",
            "error": "",
        }

    return writer_agent_node