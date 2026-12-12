from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage


class QueryExpansionService:
    """Create expanded search queries and track per-thread usage."""

    def __init__(self):
        self._query_expansion_counts = {}
        self._current_thread_id = "default"

    def set_current_thread_id(self, thread_id: str):
        self._current_thread_id = thread_id

    def get_current_thread_id(self):
        return self._current_thread_id

    def reset_query_expansion_count(self):
        self._query_expansion_counts[self._current_thread_id] = 0

    def create_tool(self, llm):

        @tool
        def query_expansion(
            original_topic: str,
            previous_queries: list[str]
        ) -> str:
            """
            Generate one improved academic search query.
            Maximum three expansions per research request.
            """

            expansion_count = self._query_expansion_counts.get(
                self.get_current_thread_id(), 0
            )

            if expansion_count >= 3:
                return "Maximum of 3 query expansions reached."

            response = llm.invoke([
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

                    2. DO NOT ADD NEW CONCEPTS.
                       Do not introduce any algorithm, method, subtopic,
                       application domain, or technical term that is not
                       already implied by the original query.

                    3. LENGTH: 10 to 30 words total.
                       If the original is already 20+ words, add almost
                       nothing. If the original is 3 words, add up to 10.
                       Never exceed 30 words.

                    4. ONLY THESE TRANSFORMATIONS ARE ALLOWED:
                       - Expand acronyms into their full form
                       - Add standard synonyms of the original terms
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

                    Previously used queries: {previous_queries}

                    Generate ONE clarified, slightly enriched academic
                    search query.

                    - Preserve the original scope exactly.
                    - Only add acronym expansions, synonyms, or a single
                      domain qualifier.
                    - Maximum 30 words.
                    - Do NOT narrow to subtopics.
                    - Do NOT add new concepts.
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

            self._query_expansion_counts[self.get_current_thread_id()] = (
                expansion_count + 1
            )

            return improved_query

        return query_expansion

_QUERY_EXPANSION_SERVICE = QueryExpansionService()
# Compatibility aliases for existing imports that inspect these module values.
QUERY_EXPANSION_COUNTS = _QUERY_EXPANSION_SERVICE._query_expansion_counts
CURRENT_THREAD_ID = "default"


def set_current_thread_id(thread_id: str):
    global CURRENT_THREAD_ID
    CURRENT_THREAD_ID = thread_id
    _QUERY_EXPANSION_SERVICE.set_current_thread_id(thread_id)


def get_current_thread_id():
    return _QUERY_EXPANSION_SERVICE.get_current_thread_id()


def reset_query_expansion_count():
    return _QUERY_EXPANSION_SERVICE.reset_query_expansion_count()


def create_query_expansion_tool(llm):
    return _QUERY_EXPANSION_SERVICE.create_tool(llm)
