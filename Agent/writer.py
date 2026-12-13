# -*- coding: utf-8 -*-

import json
import re

from Agent.node import (
    AgentNode, PauseController,
)
from langchain_core.messages import SystemMessage, HumanMessage

# Use the shared workflow state and citation tool.
from Agent.state import ResearchState
from Tools.agent_tools import citation_maker


# Set report rules to keep claims and citations tied to supplied evidence.
WRITER_SYSTEM_PROMPT = """
You are the WRITER AGENT in an AI Multi-Agent Research System. Produce a complete, formal, analytical IEEE-standard research report in Markdown (never an outline) using the research question, retrieved academic chunks, uploaded documents, paper metadata, and supplied IEEE references.

### CORE RULES & EVIDENCE DISCIPLINE
- **Traceability:** Every factual claim must map directly to a supplied evidence chunk (`Source: [N]`) or uploaded document. Never invent papers, authors, years, metrics, DOIs, or unstated experiments. If evidence is insufficient, explicitly note the limitation.
- **Synthesis:** Compare methods, findings, contributions, and limitations across sources. Clearly distinguish established findings from interpretations, research gaps, and recommendations.
- **Source Separation:** Integrate both academic and uploaded-document evidence when relevant, but keep them distinct. Never treat uploaded documents as academic papers or assign them IEEE citation numbers.
- **Formatting:** Use plain-text diagrams inside Markdown code blocks only where they genuinely clarify concepts or to show/demonstrate process.Also make tables when you are showing comparison ,results or findings.

### CITATION CONTRACT (STRICT)
- **Valid Range:** Section 4 defines the exact set of valid citation numbers `[1] ... [N_max]`. Any `[K]` outside `[1, N_max]` is a hard error. Never extrapolate numbers or use ranges (e.g., `[3-7]`) unless every number in the range exists in Section 4.
- **Cite Only Used Sources:** Cite `[N]` only when making a claim directly supported by a chunk from paper `N`. Reuse the same number per paper.
- **Prune Unused References:** Include a paper in `## References` **only** if you cited at least one of its chunks in the text. Silently drop any unused papers from Section 4.

### REQUIRED REPORT STRUCTURE
Begin with a meaningful research title, followed by these exact sections ,you can make subsections in each section and make sure report is detailed:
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

### PRE-OUTPUT VERIFICATION
Before returning the final report, verify that: (1) every factual claim traces to a supplied chunk, (2) every in-text `[N]` falls within `[1, N_max]`, and (3) `## References` matches the exact set of `[N]` cited in the body.
"""



# Use one citation format for checking and rebuilding references.
_REFERENCES_HEADING_RE = re.compile(r"(?im)^#{1,6}\s*references\s*$")
_INLINE_CITATION_RE = re.compile(r"\[(\d+)\]")


class WriterAgent(AgentNode):
    def __init__(self, llm):
        super().__init__("writer", llm=llm)

    def _add_paper(self, paper, papers, seen_papers):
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

    def extract_paper_metadata(self, state):
        # Remove duplicate papers so citation numbers stay consistent.
        papers = []
        seen_papers = set()

        for chunk in state.get("retrieved_chunks", []) or []:
            if not isinstance(chunk, dict):
                continue
            metadata = chunk.get("metadata", {})
            if isinstance(metadata, dict):
                self._add_paper(metadata.get("paper_metadata"), papers, seen_papers)

        if not papers:
            fallback_papers = (
                state.get("report_selected_papers") or []
                if state.get("report_paper_scope") == "requested_only"
                else state.get("selected_papers", []) or []
            )
            for paper in fallback_papers:
                self._add_paper(paper, papers, seen_papers)
            if state.get("report_paper_scope") != "requested_only":
                for paper in state.get("processed_papers", []) or []:
                    self._add_paper(paper, papers, seen_papers)

        return papers

    def prepare_research_evidence(self, state, papers):
        # Number each source so the model can cite the right paper.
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

    def _build_revision_instruction(self, revision_count, max_retries, critic_feedback):
        """Create paragraph-specific instructions for revising a report."""
        if not critic_feedback:
            return (
                "REVISION INSTRUCTION\n"
                "No structured issues were provided. Return the previous "
                "report unchanged.\n"
            )

        issue_blocks = []
        for issue in critic_feedback:
            if not isinstance(issue, dict):
                continue

            section = str(issue.get("section") or "(unspecified)").strip()
            severity = str(issue.get("severity") or "Major").strip()
            excerpt = str(issue.get("paragraph_excerpt") or "").strip()
            problematic_claim = str(issue.get("problematic_claim") or "").strip()
            actual_evidence = str(issue.get("actual_evidence") or "").strip()
            source = str(issue.get("source") or "").strip()
            chunk_id = str(issue.get("chunk_id") or "").strip()
            rewrite = str(issue.get("suggested_rewrite") or "").strip()
            correction = str(issue.get("suggested_correction") or "").strip()
            explanation = str(issue.get("explanation") or "").strip()

            if section.lower() == "references":
                combined = " ".join(
                    (explanation, correction, excerpt, problematic_claim)
                ).lower()
                if any(kw in combined for kw in (
                    "issue number", "page range", "page number",
                    "publication month", "volume", "article number",
                    "reference format", "ieee format",
                )):
                    print(
                        "[writer] skipping unfixable reference-format issue: "
                        f"{explanation[:80]}"
                    )
                    continue

            if not excerpt:
                excerpt = "(No paragraph excerpt supplied; use the issue details to locate it.)"

            if not rewrite or rewrite.lower() == "(no rewrite provided)":
                rewrite_display = (
                    "(none supplied; apply the correction using evidence in Section 2)"
                )
            else:
                rewrite_display = rewrite

            issue_lines = [
                f"ISSUE #{len(issue_blocks) + 1} | {severity} | {section}",
                f"Target paragraph: {excerpt}",
            ]
            if problematic_claim:
                issue_lines.append(f"Problematic claim: {problematic_claim}")
            if explanation:
                issue_lines.append(f"Why it is a problem: {explanation}")
            if actual_evidence:
                issue_lines.append(f"Relevant evidence: {actual_evidence}")
            if source or chunk_id:
                issue_lines.append(
                    f"Evidence source: {source or 'unspecified'}; "
                    f"chunk: {chunk_id or 'unspecified'}"
                )
            if correction:
                issue_lines.append(f"Correction: {correction}")
            issue_lines.append(f"Replacement: {rewrite_display}")
            issue_blocks.append("\n".join(issue_lines))

        if not issue_blocks:
            return (
                "REVISION INSTRUCTION\n"
                "No actionable structured issues were provided. Return the "
                "previous report unchanged.\n"
            )

        issues_text = "\n\n".join(issue_blocks)
        remaining = max(0, max_retries - revision_count)
        urgency = (
            "This is the final revision; fix each applicable issue."
            if remaining == 0
            else f"{remaining} revision attempt(s) remain after this."
        )

        return (
            f"REVISION {revision_count}/{max_retries}. {urgency}\n\n"
            "Use Section 6 as the baseline. Replace only the matching "
            "paragraphs below, using each supplied replacement verbatim. "
            "If no replacement is supplied, use the correction and evidence "
            "in Section 2. Skip an issue if its target cannot be found.\n\n"
            "Keep every other part unchanged, including headings, structure, "
            "lists, citations, references, tables, and diagrams. Do not add "
            "claims, citations, or references. If evidence cannot support a "
            "correction, remove only the unsupported claim. Return the "
            "complete revised report in Markdown.\n\n"
            f"ACTIONABLE ISSUES ({len(issue_blocks)}):\n{issues_text}"
        )

    def _sanitize_citations(self, report_body: str, valid_numbers: set):
        # Remove citations that do not match supplied papers.
        """Strip any [N] not in valid_numbers. Return (new_body, removed_set)."""
        if not valid_numbers:
            return report_body, set()

        removed = set()
        pieces = []
        last_end = 0
        for match in _INLINE_CITATION_RE.finditer(report_body):
            n = int(match.group(1))
            pieces.append(report_body[last_end:match.start()])
            if n in valid_numbers:
                pieces.append(match.group(0))
            else:
                removed.add(n)
            last_end = match.end()
        pieces.append(report_body[last_end:])
        new_body = "".join(pieces)

        new_body = re.sub(r"[ \t]+([,.;:])", r"\1", new_body)
        new_body = re.sub(r"[ \t]{2,}", " ", new_body)
        new_body = re.sub(r"\s+\.", ".", new_body)
        return new_body, removed

    def _stream_llm_to_report(self, llm_with_cap, messages):
        """Stream the report and stop the active request at a pause checkpoint."""
        response = PauseController.invoke_llm_with_pause(
            llm_with_cap, messages
        )
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "".join(
                str(part.get("text") or "")
                if isinstance(part, dict) and part.get("type") == "text"
                else part if isinstance(part, str) else ""
                for part in content
            ).strip()
        return str(content).strip()

    # Check that the question and sources are available before writing.
    def __call__(self, state: ResearchState) -> dict:
        llm = self._dependencies["llm"]
        # Mark the start of report generation.
        print("\n========== WRITER AGENT STARTED ==========")

        # Use the original research question so the report stays on topic.
        query = (
            state.get("original_query") or state.get("query")
            or state.get("user_message") or ""
        ).strip()
        # A report needs a research question.
        if not query:
            # Stop before generation when no question is available.
            return {
                "error": "Writer Agent could not find the original research query.",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        # Load retrieved text, chunks, and uploaded evidence for report grounding.
        retrieved_context = str(state.get("retrieved_context", "")).strip()
        # Load the chunks that can support report claims.
        retrieved_chunks = state.get("retrieved_chunks", []) or []
        # Remove surrounding whitespace from uploaded evidence.
        document_evidence = str(state.get("uploaded_document_text", "")).strip()

        # Do not present unsupported text as a research report.
        if not retrieved_chunks and not retrieved_context:
            # Return a failure instead of generating claims without evidence.
            return {
                "error": "Writer Agent received no retrieved academic evidence.",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        # Collect paper metadata used for numbering and references.
        papers = self.extract_paper_metadata(state)
        # Require identifiable sources so the report can cite them.
        if not papers:
            # Stop because there is no evidence to support a report.
            return {
                "error": "Writer Agent could not identify paper metadata.",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        # Get all citation numbers before checking the report.
        try:
            # Generate the source reference pool from paper metadata.
            citation_result = PauseController.invoke_tool_with_pause(
                citation_maker, {"papers": papers}
            )
            # Normalize the reference tool result to text.
            ieee_references = str(citation_result).strip()
            # Reject an empty reference list because citations could not be verified.
            if not ieee_references:
                # Stop because references are required to validate report citations.
                raise ValueError("Citation tool returned empty list.")
        except Exception as error:
            # Stop because a report without usable citation data cannot be validated.
            return {
                "error": f"IEEE citation generation failed: {error}",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        # Read valid citation numbers from the generated references.
        valid_numbers = {
            int(n)
            for n in re.findall(r"^\s*\[(\d+)\]", ieee_references, re.M)
        }
        # Fall back to paper order if the reference tool did not number its output.
        if not valid_numbers:
            # Use paper order when reference entries contain no explicit numbers.
            valid_numbers = set(range(1, len(papers) + 1))

        # Prepare citation-labeled chunks, falling back to retrieved context if needed.
        academic_evidence = self.prepare_research_evidence(state=state, papers=papers)
        # Use the unstructured retrieval text when no chunks could be formatted.
        if not academic_evidence:
            # Use retrieved context when chunk formatting produced no evidence.
            academic_evidence = retrieved_context
        # Stop if neither evidence representation contains usable text.
        if not academic_evidence.strip():
            # Stop because the report has no usable academic evidence.
            return {
                "error": "Writer Agent could not prepare academic evidence.",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        # Load the previous draft and critic feedback for possible revision.
        previous_report = str(state.get("report", "")).strip()
        # Remove surrounding whitespace from the critic's general feedback.
        critique = str(state.get("critique", "")).strip()
        # Load paragraph-level issues for any requested revision.
        critic_feedback = state.get("critic_feedback", []) or []
        # Read how many revisions have already been completed.
        current_revision_count = state.get("revision_count", 0) or 0
        # Read 'workflow_status' from workflow state.
        workflow_status = state.get("workflow_status", "")

        # Detect a revision from both an existing draft and the workflow status.
        is_revision = bool(
            previous_report and workflow_status == "revision_requested"
        )

        # Add revision instructions only when responding to critic feedback.
        if is_revision:
            # Increment the revision number only for a new revision pass.
            revision_count = current_revision_count + 1
        else:
            # Keep the current count for the initial report.
            revision_count = current_revision_count

        # Read the retry limit so the revision prompt can reflect remaining attempts.
        max_retries = state.get("max_retries", 2) or 2

        # Map paper order to citation numbers for the generation prompt.
        paper_index = []
        # Number each paper so its metadata matches the report's citations.
        for index, paper in enumerate(papers, start=1):
            # Include only metadata needed to identify each source.
            paper_index.append({
                "citation_number": index,
                "title": paper.get("title", "Unknown"),
                "authors": paper.get("authors", []),
                "year": paper.get("year", "Unknown"),
                "doi": paper.get("doi", ""),
            })

        # Check whether an existing report is being revised.
        if is_revision:
            # Build instructions that limit edits to paragraphs flagged by the critic.
            task_instruction = self._build_revision_instruction(
                revision_count=revision_count,
                max_retries=max_retries,
                critic_feedback=critic_feedback,
            )
            revision_context = f"""
=========================================================
6. PREVIOUS REPORT
=========================================================

{previous_report}

=========================================================
7. CRITIC'S GENERAL EXPLANATION
=========================================================

{critique}
"""

        else:
            task_instruction = "INITIAL REPORT: Answer the research question."
            revision_context = ""

        # Combine the question, evidence, reference pool, and revision context.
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
4. VALID CITATION NUMBERS AND PAPER INDEX
=========================================================

Use only these citation numbers: {sorted(valid_numbers)}
Highest valid number: [{max(valid_numbers)}].

{json.dumps(paper_index, indent=2, default=str)}

=========================================================
5. IEEE REFERENCE POOL
=========================================================

{ieee_references}

{revision_context}

=========================================================
FINAL INSTRUCTIONS
=========================================================

Return the report only, without commentary.
"""

        # Send report rules separately from the request-specific evidence.
        messages = [
            SystemMessage(content=WRITER_SYSTEM_PROMPT),
            HumanMessage(content=human_prompt),
        ]

        # Treat an empty response as a failed report.
        try:
            # Stream the report so long generation remains visible to the user.
            report = self._stream_llm_to_report(llm, messages)
            # Reject empty text before citation cleanup or critic review.
            if not report:
                # Treat empty generated text as a failed report.
                raise ValueError("Writer LLM returned an empty report.")
        except Exception as error:
            # Return the generation failure so the workflow does not claim success.
            return {
                "error": f"Writer Agent report generation failed: {error}",
                "workflow_status": "writer_failed",
                "current_agent": "writer_agent",
            }

        # Rebuild references from valid citations instead of trusting the model's list.
        # ---------------------------------------------------------
        # Layer 2 + 3 enforcement (post-generation):
        #   2. Strip any in-text [N] outside the valid set.
        #   3. Drop the LLM's References section entirely.
        #      Rebuild References using only papers actually cited.
        # ---------------------------------------------------------
        # Remove the model's bibliography so it can be rebuilt from used citations.
        references_match = _REFERENCES_HEADING_RE.search(report)
        body_only = report[:references_match.start()] if references_match else report
        # Strip citation numbers that do not refer to supplied papers.
        body_only, removed = self._sanitize_citations(body_only, valid_numbers)
        # Log any citations that did not match supplied sources.
        if removed:
            # Log removed citations so unsupported references can be diagnosed.
            print(f"[writer] stripped undefined citations: {sorted(removed)}")

        # Find which valid sources the report actually cites.
        used_numbers = set()
        for match in _INLINE_CITATION_RE.finditer(body_only):
            number = int(match.group(1))
            if number in valid_numbers:
                used_numbers.add(number)
        used_papers = [
            papers[number - 1]
            for number in sorted(used_numbers)
            if 1 <= number <= len(papers)
        ]
        used_references = ""
        if used_papers:
            try:
                result = PauseController.invoke_tool_with_pause(
                    citation_maker, {"papers": used_papers}
                )
                used_references = str(result).strip()
            except Exception as error:
                print(f"[writer] citation_maker failed on used subset: {error}")

        # Replace any model bibliography with the rebuilt references section.
        report = body_only.rstrip() + "\n\n## References\n\n" + used_references
        # Add spacing after a non-empty references list.
        if used_references:
            # Separate the final reference entry from following content.
            report += "\n"

        # Log the source-pool and cited-source counts.
        print(
            f"[writer] papers in pool: {len(papers)} | "
            f"papers actually cited: {len(used_numbers)} "
            f"{sorted(used_numbers)}"
        )

        # Save details for every source cited in the report.
        citation_records = []
        # Process each index in the current results.
        for index in sorted(used_numbers):
            # Skip invalid indices even though citation validation normally excludes them.
            if 1 <= index <= len(papers):
                # Resolve the citation number back to its paper metadata.
                paper = papers[index - 1]
                # Store fields needed by downstream UI and report state.
                citation_records.append({
                    "citation_number": index,
                    "title": paper.get("title", ""),
                    "authors": paper.get("authors", []),
                    "year": paper.get("year"),
                    "doi": paper.get("doi", ""),
                })

        # Keep the metadata for exactly the sources used in the report.
        used_paper_metadata = [
            papers[n - 1] for n in sorted(used_numbers)
            if 1 <= n <= len(papers)
        ]

        # Preserve original evidence chunks for the critic's fact checking.
        source_evidence_chunks = (
            state.get("source_evidence_chunks") or retrieved_chunks
        )

        # Copy prior revision history before appending the new draft.
        report_history = list(state.get("report_history", []) or [])
        # Record this report and the sources it cites.
        report_history.append({
            "type": "writer_report",
            "revision_count": revision_count,
            "report": report,
            "citations": citation_records,
            "references": used_paper_metadata,
        })

        # Log completion and the number of sources in the final references.
        print(
            f"Writer report generated. Revision count: {revision_count} | "
            f"Papers in references: {len(used_paper_metadata)}"
        )

        # Return the report, citations, revision state, and critic handoff.
        return {
            "report": report,
            "report_content": report,
            "answer": "",
            "citations": citation_records,
            "references": used_paper_metadata,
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

def create_writer_node(llm):
    return WriterAgent(llm)