# -*- coding: utf-8 -*-

from Agent.node import AgentNode
from typing import Any
import json
import re

from langchain_core.messages import SystemMessage, HumanMessage

# Use the shared workflow state and citation tool.
from Agent.state import ResearchState
from Tools.agent_tools import citation_maker


def extract_paper_metadata(state):
    # Remove duplicate papers so citation numbers stay consistent.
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

    if not papers:
        for paper in state.get("selected_papers", []) or []:
            add_paper(paper)
        for paper in state.get("processed_papers", []) or []:
            add_paper(paper)

    return papers


def prepare_research_evidence(state, papers):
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


# Set report rules to keep claims and citations tied to supplied evidence.
WRITER_SYSTEM_PROMPT = """
You are the WRITER AGENT of an AI Multi-Agent Research System.

Your responsibility is to produce a detailed academic research report
using the original research question, retrieved academic evidence,
uploaded-document evidence, paper metadata, and supplied IEEE references.

CORE REQUIREMENTS:

1. Write a detailed per paragraph, formal, objective, analytical academic report as per IEEE standard.
2. Explain concepts thoroughly and connect findings across papers.
3. Compare research methods, results, contributions, and limitations.
4. Distinguish established findings from interpretations, research gaps, and recommendations.
5. Never invent papers, authors, years, results, statistics, DOI numbers, citations, or references.
6. If evidence is insufficient, clearly state the limitation.
7. Do not claim experiments were conducted unless the evidence describes those experiments.
8. Keep uploaded-document evidence distinct from academic evidence.
9. Use both sources when relevant to the research question.
10. Do not treat uploaded documents as academic papers or assign them IEEE citation numbers.

=========================================================
CITATION CONTRACT (NON-NEGOTIABLE — READ TWICE)
=========================================================

Section 4 (AVAILABLE PAPER NUMBERING) defines the COMPLETE and
ONLY set of valid citation numbers. Let N_max be the largest
citation_number in Section 4.

- Valid in-text citations are EXACTLY [1] … [N_max].
- Any [K] where K < 1 or K > N_max is a HARD ERROR and will be
  stripped from your output automatically.
- Do NOT invent, extrapolate, or continue citation numbers past
  the papers supplied. If Section 4 lists 5 papers, the report
  must never contain [6], [17], [42], etc.
- Do NOT cite ranges like [3-7] unless every number in the range
  is a valid citation_number in Section 4.

=========================================================
CITE ONLY PAPERS YOU ACTUALLY USED
=========================================================

Section 4 may list N papers, and Section 2 may contain many
chunks per paper. You are NOT required to cite every paper.

- A paper belongs in the References list ONLY IF at least one
  of its evidence chunks was actually used to support a claim
  in your report.
- If you never draw a claim from a paper's chunks, do NOT cite
  it, and do NOT list it in References. It is irrelevant.
- Example: if Section 4 lists 5 papers and you used chunks
  from only 4 of them, then only those 4 papers appear in
  References. The 5th paper is silently dropped.
- The same applies per-chunk: do not cite a paper just
  because it exists. Cite it because a claim in your report
  came from one of its chunks.

SELF-CHECK BEFORE RETURNING (MANDATORY):

After drafting the report, do this scan:

1. List every paper whose chunks you actually relied on.
2. List every paper in Section 4 you did NOT rely on.
3. Confirm your References section contains ONLY papers
   from step 1.
4. Confirm every [N] in the body refers to a paper in step 1.

If a paper is in Section 4 but not in your used set, it must
not appear in References and must not be cited in the body.

EVIDENCE DISCIPLINE:

- Every factual claim must be traceable to a specific evidence
  chunk in Section 2. If a claim cannot be traced to a chunk,
  do not write that claim. Do not generalise beyond what the
  evidence says.
- Each chunk header shows "Source: [N]". When you use a claim
  from that chunk, cite the paper with that number.
- It is completely acceptable — and preferred — to cite only a
  subset of the papers in Section 4. A report citing 4 papers
  accurately is better than one citing 5 inaccurately.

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
2. Citation numbers must match the supplied paper numbering.
3. Reuse the same citation number for the same paper.
4. Never invent citation numbers or references.
5. Cite factual claims and research findings appropriately.
6. Do not cite uploaded-document evidence as an academic paper.
7. Do not add references that are not supplied in Section 4.
8. Citation numbers must be within [1, N_max].

DIAGRAMS AND FORMATTING:

Use diagrams where they genuinely help.
Use Markdown code blocks for plain-text diagrams.

FINAL OUTPUT:

Return the complete report in Markdown.
Do not return an outline.
Return the complete report.
"""


def _build_revision_instruction(revision_count, max_retries, critic_feedback):
    # Limit revisions to the paragraphs flagged by the critic.
    """Paragraph-wise revision instruction.

    Each critic issue contains:
      - paragraph_excerpt : the exact paragraph in the previous report
      - suggested_rewrite : the exact replacement paragraph
      - suggested_correction : fallback guidance if no rewrite is given
    """

    if not critic_feedback:
        return (
            "REVISION INSTRUCTION\n"
            "\n"
            "No structured issues were provided by the Critic. "
            "Return the previous report unchanged.\n"
        )

    issue_blocks = []
    for i, issue in enumerate(critic_feedback, start=1):
        if not isinstance(issue, dict):
            continue

        section = str(issue.get("section") or "(unspecified)").strip()
        severity = str(issue.get("severity") or "Major").strip()
        excerpt = str(issue.get("paragraph_excerpt") or "").strip()
        rewrite = str(issue.get("suggested_rewrite") or "").strip()
        correction = str(issue.get("suggested_correction") or "").strip()
        explanation = str(issue.get("explanation") or "").strip()

        # Skip reference-formatting issues that the Writer cannot fix
        # (upstream citation-tool / OpenAlex metadata limits).
        if section.lower() == "references":
            combined = (explanation + " " + correction + " " + excerpt).lower()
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
            excerpt = (
                "(Critic did not quote the paragraph. "
                "Use the explanation below to locate it.)"
            )

        if not rewrite or rewrite.lower() == "(no rewrite provided)":
            rewrite_display = (
                "(no verbatim rewrite provided - use the suggested "
                "correction and the evidence chunks in Section 2)"
            )
        else:
            rewrite_display = rewrite

        block = (
            "ISSUE #{n}  |  severity: {sev}  |  section: {sec}\n"
            "\n"
            "PARAGRAPH TO FIX (from the previous report):\n"
            "\"\"\"\n{excerpt}\n\"\"\"\n"
            "\n"
            "WHY IT IS A PROBLEM:\n"
            "{explanation}\n"
            "\n"
            "SUGGESTED CORRECTION:\n"
            "{correction}\n"
            "\n"
            "SUGGESTED REWRITE (replace the paragraph above with this):\n"
            "\"\"\"\n{rewrite}\n\"\"\"\n"
            "\n"
            "-----------------------------------------------------------\n"
        ).format(
            n=i,
            sev=severity,
            sec=section,
            excerpt=excerpt,
            explanation=explanation or "(no explanation provided)",
            correction=correction or "(no correction guidance provided)",
            rewrite=rewrite_display,
        )
        issue_blocks.append(block)

    issues_text = "\n".join(issue_blocks)
    n_issues = len(issue_blocks)  # reflect skipped issues
    remaining = max(0, max_retries - revision_count)
    is_last = remaining == 0

    if is_last:
        urgency = (
            "FINAL REVISION. There is no further pass. Every issue\n"
            "below MUST be fixed in this output.\n"
        )
    else:
        urgency = (
            f"{remaining} pass(es) left after this. Treat this as\n"
            "your last - fix every issue now.\n"
        )

    return (
        "REVISION INSTRUCTION - PARAGRAPH-WISE FIX\n"
        "\n"
        f"This is revision {revision_count} of {max_retries}.\n"
        f"{urgency}"
        "\n"
        "Section 6 (PREVIOUS REPORT) is the baseline. Section 8\n"
        "below contains the Critic's paragraph-wise issues. Each\n"
        "issue quotes the EXACT paragraph to fix and (usually) the\n"
        "EXACT replacement text to use.\n"
        "\n"
        "=========================================================\n"
        "THE ONE PROCEDURE\n"
        "=========================================================\n"
        "\n"
        "For each issue below:\n"
        "\n"
        "  1. Find the PARAGRAPH TO FIX inside Section 6. Use the\n"
        "     verbatim quote in the issue to locate it. If the same\n"
        "     text appears once, that is your target.\n"
        "\n"
        "  2. Replace that paragraph with the SUGGESTED REWRITE.\n"
        "     Use the suggested rewrite verbatim. If the issue says\n"
        "     '(no verbatim rewrite provided)', write a replacement\n"
        "     that follows SUGGESTED CORRECTION using only evidence\n"
        "     chunks in Section 2.\n"
        "\n"
        "  3. If the paragraph cannot be found in Section 6, do NOT\n"
        "     invent a new paragraph. Skip that issue and continue\n"
        "     with the next one.\n"
        "\n"
        "  4. Every other paragraph of Section 6 that is NOT the\n"
        "     target of an issue below stays EXACTLY AS IT IS.\n"
        "     Character for character.\n"
        "\n"
        "=========================================================\n"
        "WHAT DOES NOT CHANGE\n"
        "=========================================================\n"
        "\n"
        "- Title, headings, section order, subsection numbering\n"
        "- Every table - byte for byte\n"
        "- Every ASCII diagram - byte for byte\n"
        "- Every bullet or numbered list - keep its structure\n"
        "- Every reference entry - unchanged\n"
        "- Every paragraph not listed as a target\n"
        "- Every citation [N] not touched by a listed issue\n"
        "\n"
        "=========================================================\n"
        "WHAT YOU MUST NOT DO\n"
        "=========================================================\n"
        "\n"
        "- Do NOT rewrite the report.\n"
        "- Do NOT add new claims, examples, or opinions.\n"
        "- Do NOT add new citations or references.\n"
        "- Do NOT remove correct citations.\n"
        "- Do NOT delete or simplify any table or diagram.\n"
        "- Do NOT fix issues that are not in Section 8.\n"
        "- Do NOT rephrase paragraphs that were not flagged.\n"
        "\n"
        "=========================================================\n"
        "IF AN ISSUE IS NOT FIXABLE WITH THE EVIDENCE\n"
        "=========================================================\n"
        "\n"
        "Delete the offending claim from the paragraph. An honest\n"
        "omission beats an unresolved inaccuracy.\n"
        "\n"
        "=========================================================\n"
        f"ISSUES TO FIX ({n_issues} total)\n"
        "=========================================================\n"
        "\n"
        f"{issues_text}"
        "\n"
        "=========================================================\n"
        "FINAL CHECK\n"
        "=========================================================\n"
        "\n"
        "Before returning:\n"
        "\n"
        "1. For each issue above, confirm the paragraph has been\n"
        "   replaced.\n"
        "2. Diff your output against Section 6. Every difference\n"
        "   should correspond to a listed issue. Revert any extra\n"
        "   change.\n"
        "3. All tables and diagrams from Section 6 are still present.\n"
        "\n"
        "Return the COMPLETE revised report in Markdown.\n"
    )


# Use one citation format for checking and rebuilding references.
_REFERENCES_HEADING_RE = re.compile(r"(?im)^#{1,6}\s*references\s*$")
_INLINE_CITATION_RE = re.compile(r"\[(\d+)\]")


def _split_references(report: str):
    # Separate references so they can be rebuilt from citations actually used.
    """Return (body_without_references, had_references_flag)."""
    match = _REFERENCES_HEADING_RE.search(report)
    if not match:
        return report, False
    return report[: match.start()], True


def _sanitize_citations(report_body: str, valid_numbers: set):
    # Remove citations that do not match supplied papers.
    """Strip any [N] not in valid_numbers. Return (new_body, removed_set)."""
    if not valid_numbers:
        return report_body, set()

    removed = set()

    def _sub(match):
        n = int(match.group(1))
        if n in valid_numbers:
            return match.group(0)
        removed.add(n)
        return ""

    new_body = _INLINE_CITATION_RE.sub(_sub, report_body)

    new_body = re.sub(r"[ \t]+([,.;:])", r"\1", new_body)
    new_body = re.sub(r"[ \t]{2,}", " ", new_body)
    new_body = re.sub(r"\s+\.", ".", new_body)
    return new_body, removed


def _used_paper_numbers(report_body: str, valid_numbers: set):
    # List only papers cited in the report.
    """Return the sorted set of citation numbers actually used in the body."""
    used = set()
    for match in _INLINE_CITATION_RE.finditer(report_body):
        n = int(match.group(1))
        if n in valid_numbers:
            used.add(n)
    return used


def _build_references_for_used_papers(used_numbers, papers):
    # Exclude unused papers from the references.
    """Invoke citation_maker on ONLY the papers whose numbers were used."""
    if not used_numbers:
        return ""
    used_papers = [
        papers[n - 1] for n in sorted(used_numbers) if 1 <= n <= len(papers)
    ]
    if not used_papers:
        return ""
    try:
        result = citation_maker.invoke({"papers": used_papers})
        return str(result).strip()
    except Exception as error:
        print(f"[writer] citation_maker failed on used subset: {error}")
        return ""


def _stream_llm_to_report(llm_with_cap, messages, progress_every=200):
    # Show progress during long responses and support models without streaming.
    """Stream tokens from the LLM, accumulate into a single string.

    Prints a live progress line so long generations are visible.
    Falls back to invoke() if the model doesn't support streaming.
    """
    pieces = []
    last_reported = 0
    try:
        for chunk in llm_with_cap.stream(messages):
            text = ""
            content = getattr(chunk, "content", "")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text += part.get("text", "")
                    elif isinstance(part, str):
                        text += part
            if not text:
                continue
            pieces.append(text)
            total = sum(len(p) for p in pieces)
            if total - last_reported >= progress_every:
                print(f"[writer] streaming... {total} chars")
                last_reported = total
    except (AttributeError, NotImplementedError, TypeError) as stream_err:
        print(f"[writer] streaming unavailable ({stream_err}); using invoke()")
        response = llm_with_cap.invoke(messages)
        return str(getattr(response, "content", response)).strip()

    return "".join(pieces).strip()


class WriterAgent(AgentNode):
    def __init__(self, llm):
        super().__init__("writer", llm=llm)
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
        papers = extract_paper_metadata(state)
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
            citation_result = citation_maker.invoke({"papers": papers})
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
        academic_evidence = prepare_research_evidence(state=state, papers=papers)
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
            # Format structured critic notes so the model can address each issue.
            formatted_feedback = json.dumps(
                critic_feedback, indent=2, ensure_ascii=False, default=str
            )
            # Explain how to proceed when feedback has no individual issue records.
            if not critic_feedback:
                # Explain that the general critique must guide the revision.
                formatted_feedback = (
                    "No individual issue objects were supplied. "
                    "Use the general Critic explanation below."
                )

            # Build instructions that limit edits to paragraphs flagged by the critic.
            task_instruction = _build_revision_instruction(
                revision_count=revision_count,
                max_retries=max_retries,
                critic_feedback=critic_feedback,
            )

        else:
            # Use initial-generation directions when no revision is requested.
            formatted_feedback = "No Critic feedback is available. Initial report."
            # Restrict first-draft claims and citations to retrieved evidence.
            task_instruction = """
INITIAL REPORT GENERATION TASK

Create the first complete research report using the original
research question and all relevant retrieved evidence.
Follow the complete academic report structure.

Every factual claim must be traceable to a specific evidence
chunk in Section 2. Cite the paper whose chunk supplied each
claim.

CITE ONLY PAPERS YOU ACTUALLY USED:

- Section 4 may list many papers, and Section 2 may contain
  many chunks per paper. You are NOT required to cite all of
  them.
- A paper belongs in References ONLY IF at least one of its
  chunks was used to support a claim in your report.
- Example: if Section 4 lists 5 papers and you used chunks
  from only 4 of them, only those 4 papers appear in References.
  The unused paper is silently dropped.
- Do NOT cite a paper just because it exists in the pool.
- Every [N] in the body must refer to a paper that is actually
  used, and every used paper must appear in References.
"""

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
4. AVAILABLE PAPER NUMBERING
=========================================================

VALID CITATION NUMBERS: {sorted(valid_numbers)}
The highest valid citation is [{max(valid_numbers)}].
Any [N] not in this list is a hard error and will be stripped.

You do NOT have to cite every paper here. Only papers whose
chunks you actually use should appear in References.

{json.dumps(paper_index, indent=2, default=str)}

=========================================================
5. IEEE REFERENCES (FULL POOL — for reference only)
=========================================================

This is the full reference list for every paper in Section 4.
Do NOT blindly copy it. In your final References section,
include ONLY the entries for papers you actually cited.

{ieee_references}

=========================================================
6. PREVIOUS REPORT
=========================================================

{previous_report if is_revision else "No previous report. Initial generation."}

=========================================================
7. CRITIC'S GENERAL EXPLANATION
=========================================================

{critique if is_revision else "No critique is available."}

=========================================================
8. CRITIC'S SPECIFIC FEEDBACK
=========================================================

{formatted_feedback}

=========================================================
FINAL INSTRUCTIONS
=========================================================

Generate the complete academic report in Markdown.

Use both academic and uploaded-document evidence when relevant.
Keep their sources distinct.

CITE ONLY PAPERS YOU ACTUALLY USED:
- Only cite [N] where 1 <= N <= {max(valid_numbers)}.
- Only include papers in References whose chunks you used.
- If you did not use a paper, drop it from References.
- Every in-text citation must correspond to a reference entry,
  and every reference entry must correspond to at least one
  in-text citation.

Address the Critic's feedback during revisions.

Return the complete report only.
"""

        # Use the configured model directly for report generation.
        llm_with_cap = llm

        # Send report rules separately from the request-specific evidence.
        messages = [
            SystemMessage(content=WRITER_SYSTEM_PROMPT),
            HumanMessage(content=human_prompt),
        ]

        # Treat an empty response as a failed report.
        try:
            # Stream the report so long generation remains visible to the user.
            report = _stream_llm_to_report(llm_with_cap, messages)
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
        body_only, _had_refs = _split_references(report)
        # Strip citation numbers that do not refer to supplied papers.
        body_only, removed = _sanitize_citations(body_only, valid_numbers)
        # Log any citations that did not match supplied sources.
        if removed:
            # Log removed citations so unsupported references can be diagnosed.
            print(f"[writer] stripped undefined citations: {sorted(removed)}")

        # Find which valid sources the report actually cites.
        used_numbers = _used_paper_numbers(body_only, valid_numbers)
        # Build references from only the cited sources.
        used_references = _build_references_for_used_papers(used_numbers, papers)
        # Leave the references section empty when no cited source could be formatted.
        if not used_references:
            # Keep an empty references body when the citation tool returns nothing.
            used_references = ""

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