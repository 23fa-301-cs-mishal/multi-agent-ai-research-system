from contextvars import ContextVar
from Agent.node import PauseController

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig


class QueryExpansionService:
    """Create expanded search queries and track per-thread usage."""

    def __init__(self):
        self._query_expansion_counts = {}
        self._current_thread_id = ContextVar(
            f"query_expansion_thread_id_{id(self)}",
            default="default",
        )

    def set_current_thread_id(self, thread_id: str):
        self._current_thread_id.set(str(thread_id or "default"))

    def get_current_thread_id(self):
        return self._current_thread_id.get()

    def reset_query_expansion_count(self, thread_id: str | None = None):
        thread_id = str(thread_id or self.get_current_thread_id())
        self._query_expansion_counts[thread_id] = 0

    def create_tool(self, llm):

        @tool
        def query_expansion(
            original_topic: str,
            previous_queries: list[str],
            config: RunnableConfig,
            selected_paper_titles: list[str] | None = None,
        ) -> str:
            """
            Generate one improved academic search query.
            Maximum three expansions per research request.
            """

            configurable = config.get("configurable", {})
            thread_id = str(
                configurable.get("thread_id")
                or self.get_current_thread_id()
            )
            expansion_count = self._query_expansion_counts.get(thread_id, 0)

            if expansion_count >= 3:
                return "Maximum of 3 query expansions reached."

            response = PauseController.invoke_llm_with_pause(llm, [
                SystemMessage(content="""
                    You are an academic search query expansion assistant.

                    The output of this tool is fed DIRECTLY into a semantic
                    paper database search. If you make the query too long,
                    too narrow, or add concepts not in the original, the
                    database will return the WRONG papers. Your job is
                    therefore to CLARIFY and slightly ENRICH, not to expand
                    into a research prompt.

                    HARD RULES - follow exactly:

                    1. PRESERVE ORIGINAL SCOPE.
                       If the user asked about "reinforcement learning for
                       robotics", the expansion must stay about
                       reinforcement learning for robotics. Do NOT narrow
                       to a specific algorithm, application, or subtopic.
                       Do NOT broaden to a different domain.

                    2. USE SELECTED PAPER TITLES AS CONTEXT.
                       The titles identify the papers available for
                       retrieval. Use title terminology only when it is
                       relevant to the original query. Do not shift the
                       user's topic to match an unrelated title.

                    3. LENGTH: 10 to 30 words total.
                       If the original is already 20+ words, add almost
                       nothing. If the original is 3 words, add up to 10.
                       Never exceed 30 words.

                    4. ONLY THESE TRANSFORMATIONS ARE ALLOWED:
                       - Expand acronyms into their full form
                       - Add standard synonyms of the original terms
                       - Use relevant terms from selected paper titles
                       - Add a single domain qualifier if it clarifies
                       - Reorder for clarity
                       Nothing else.

                    5. Do NOT repeat any previous query verbatim.

                    6. Return ONLY the expanded query on a single line.
                       No quotes, no explanation, no markdown, no preamble.

                    GOOD EXAMPLES:

                    Original: "BERT fine-tuning"
                    Expanded: "BERT language model fine-tuning for NLP tasks"
                    (8 words. Same scope. Only acronym expanded to
                     "language model" and domain qualifier "NLP tasks"
                     added.)

                    Original: "reinforcement learning robotics"
                    Expanded: "reinforcement learning for robotic control
                               and manipulation"
                    (9 words. Same scope. Only slight phrasing and one
                     clarifying term added.)

                    Original: "protein folding prediction"
                    Expanded: "protein structure and folding prediction
                               methods"
                    (7 words. Same scope. Synonym added.)

                    Original: "CRISPR gene editing"
                    Expanded: "CRISPR-Cas9 gene editing techniques"
                    (5 words. Same scope. Only the more specific standard
                     term "CRISPR-Cas9" added.)

                    BAD EXAMPLES (do NOT do this - these break retrieval):

                    Bad: "Comparative analysis of BERT-based language model
                         fine-tuning strategies across downstream NLP
                         benchmarks: hyperparameter optimization, layer
                         freezing, adapter architectures, catastrophic
                         forgetting mitigation, and domain-adaptive
                         pretraining approaches for classification,
                         question answering, and named entity recognition
                         tasks in low-resource and multilingual settings"
                    (55+ words. Narrows to 6 specific subtopics that
                     were not in the original. Adds concepts. Way over
                     length. Will retrieve wrong papers.)

                    Bad: "Deep learning approaches to neural network
                         optimization in computer vision and image
                         classification"
                    (Original asked about reinforcement learning for
                     robotics. This query is a completely different
                     topic. Scope drift - always wrong.)

                    Bad: "machine learning"
                    (Original asked about protein folding prediction.
                     This query is far too broad - it will retrieve
                     thousands of irrelevant papers and none of them
                     will be specifically about protein folding.)

                    REMEMBER: The user already knows what topic they
                    want. Your job is to make that topic SEARCHABLE,
                    not to reshape it into something more "interesting".
                """),
                HumanMessage(content=f"""
                    Original research topic: {original_topic}

                    Selected paper titles: {selected_paper_titles or []}

                    Previously used queries: {previous_queries}

                    Generate ONE academic search query that preserves the
                    original research topic and uses relevant terminology
                    from the selected paper titles to target the available
                    papers.

                    - Preserve the original scope exactly.
                    - Use title terms only when they clarify the original
                      topic; do not include unrelated title concepts.
                    - Do not simply concatenate all paper titles.
                    - Maximum 30 words.
                    - Do NOT narrow to subtopics.
                    - Do NOT change the topic.
                """)
            ])

            improved_query = response.content

            if not isinstance(improved_query, str):
                improved_query = str(improved_query)

            improved_query = improved_query.strip().strip('"').strip("'")

            if not improved_query:
                return "Unable to generate an improved query."

            # Hard length guard - reject runaway expansions.
            word_count = len(improved_query.split())
            if word_count > 40:
                print(
                    f"[QUERY EXPANSION] Rejected - expansion is "
                    f"{word_count} words (max 40). Falling back to original."
                )
                return "Unable to generate an improved query."

            self._query_expansion_counts[thread_id] = expansion_count + 1

            return improved_query

        return query_expansion

_QUERY_EXPANSION_SERVICE = QueryExpansionService()


def set_current_thread_id(thread_id: str):
    _QUERY_EXPANSION_SERVICE.set_current_thread_id(thread_id)


def get_current_thread_id():
    return _QUERY_EXPANSION_SERVICE.get_current_thread_id()


def reset_query_expansion_count(thread_id: str | None = None):
    return _QUERY_EXPANSION_SERVICE.reset_query_expansion_count(thread_id)


def create_query_expansion_tool(llm):
    return _QUERY_EXPANSION_SERVICE.create_tool(llm)
