from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage

QUERY_EXPANSION_COUNTS = {}
CURRENT_THREAD_ID = "default"


def set_current_thread_id(thread_id: str):
    global CURRENT_THREAD_ID
    CURRENT_THREAD_ID = thread_id


def get_current_thread_id():
    return CURRENT_THREAD_ID


def reset_query_expansion_count():
    QUERY_EXPANSION_COUNTS[CURRENT_THREAD_ID] = 0


def create_query_expansion_tool(llm):

    @tool
    def query_expansion(
        original_topic: str,
        previous_queries: list[str]
    ) -> str:
        """
        Generate one improved academic search query.
        Maximum three expansions per research request.
        """

        expansion_count = QUERY_EXPANSION_COUNTS.get(
            get_current_thread_id(), 0
        )

        if expansion_count >= 3:
            return "Maximum of 3 query expansions reached."

        response = llm.invoke([
            SystemMessage(content="""
                You are an academic research query expansion assistant.

                Rules:
                1. Preserve the original research intent.
                2. Generate exactly ONE alternative academic query.
                3. Include relevant what, when and how aspects.
                4. Use relevant technical terminology.
                5. Do not repeat previous queries.
                6. Return only the improved query.
            """),
            HumanMessage(content=f"""
                Original research topic: {original_topic}
                Previously used queries: {previous_queries}

                Generate one improved academic search query.
            """)
        ])

        improved_query = response.content

        if not isinstance(improved_query, str):
            improved_query = str(improved_query)

        improved_query = improved_query.strip().strip('"').strip("'")

        if not improved_query:
            return "Unable to generate an improved query."

        QUERY_EXPANSION_COUNTS[get_current_thread_id()] = (
            expansion_count + 1
        )

        return improved_query

    return query_expansion