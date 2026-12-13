from typing import Any, TypedDict
from langgraph.graph import MessagesState


# Allow missing fields because paper sources provide different metadata.
class PaperMetadata(TypedDict, total=False):
    title: str
    authors: list[str]
    year: int
    publication_date: str
    journal: str
    journal_publisher: str
    volume: str
    cited_by_count: int
    paper_type: str
    open_access: bool
    doi: str
    pdf_url: str
    pdf_source: Any
    openalex_id: str
    pdf_urls: list[str]
    relevance_score: float
    extraction_pdf_url: str


# Keep source details so claims and citations can be checked.
class ChunkMetadata(TypedDict, total=False):
    chunk_id: str
    source: str
    thread_id: str
    paper_metadata: PaperMetadata


# Keep the paper metadata in a consistent wrapper.
class ResearchPaper(TypedDict, total=False):
    metadata: PaperMetadata


# Keep text and source details together for traceable evidence.
class ResearchChunk(TypedDict, total=False):
    content: str
    metadata: ChunkMetadata
    relevance_score: float


# Track upload status because some files may not be ready.
class UploadedDocument(TypedDict, total=False):
    document_id: str
    filename: str
    file_path: str
    file_type: str
    content: str
    source: str
    thread_id: str
    status: str


# Keep tool results so failures can be explained.
class ToolExecution(TypedDict, total=False):
    tool_name: str
    input: Any
    output: Any
    status: str
    error: str


# Allow each graph step to update only the fields it needs.
class ResearchState(MessagesState, total=False):

    # Keep conversation identity and the user's wording for follow-ups.
    user_id: int
    user_memory: str
    thread_id: str
    user_message: str
    conversation_history: list[dict[str, str]]
    prior_report_context: str
    pending_paper_query: str
    query: str
    original_query: str
    retrieval_query: str

    # Track query variants to avoid repeating searches.
    search_queries: list[str]
    expansion_attempts: int

    # Store routing decisions for the next graph step.
    task_type: str
    current_agent: str
    next_agent: str
    workflow_status: str
    output_mode: str
    report_paper_scope: str
    report_selected_papers: list[ResearchPaper]
    related_to_previous_research: bool
    reuse_prior_papers: bool

    # Keep evidence separate from the final answer.
    combined_evidence_context: str
    answer: str

    internal_retrieved_chunks: list[dict[str, Any]]
    internal_retrieved_context: str
    internal_rag_statistics: dict[str, Any]

    # Keep document status so unusable uploads can be identified.
    uploaded_documents: list[UploadedDocument]
    processed_documents: list[UploadedDocument]
    failed_documents: list[dict[str, Any]]
    uploaded_document_text: str

    # Keep paper choices when the workflow pauses for the user.
    research_papers: list[ResearchPaper]
    selected_papers: list[ResearchPaper]
    requested_paper_numbers: list[int]
    requested_paper_count: int

    processed_papers: list[dict[str, Any]]
    failed_papers: list[dict[str, Any]]
    ingested_paper_chunks: dict[str, int]

    # Share retrieved evidence and its scores with the writer and critic.
    retrieved_chunks: list[ResearchChunk]
    retrieved_context: str
    academic_rag_statistics: dict[str, Any]

    papers_avg: float
    chunks_avg: float
    paper_coverage: float
    quality_score: float

    citations: list[dict[str, Any]]
    references: list[dict[str, Any]]

    # Track report revisions and critic approval.
    report: str
    report_content: str
    source_evidence_chunks: list[ResearchChunk]

    critic_quality_score: float
    critic_evaluation: dict[str, Any]
    critic_feedback: list[dict[str, Any]]
    critique: str
    report_approved: bool

    revision_count: int
    max_retries: int

    report_history: list[dict[str, Any]]
    report_status: str
    report_available: bool
    quality_target_met: bool

    # Keep tool activity available for status and troubleshooting.
    tools_used: list[str]
    tool_statistics: dict[str, int]
    tool_executions: list[ToolExecution]

    report_format: str
    export_result: dict[str, Any]
    download_file_path: str

    # Expose pause and error state to the caller.
    pause_requested: bool
    resume_requested: bool
    is_paused: bool

    error: str
    errors: list[str]