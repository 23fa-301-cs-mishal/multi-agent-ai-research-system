import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

load_dotenv(override=True)
key = os.getenv("OPENROUTER_API_KEY")
print(f"Using key: {key[:15]}...\n")

MODELS = [
   "nvidia/nemotron-3.5-super-vl:free",
       "nvidia/nemotron-3.5-lightning:free",
       "nvidia/nemotron-3-ultra-550b-a55b:free",
       "particle-ai/particle-1:free",
       "baidu/ernie-5.5-flash-preview:free",
       "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
       "recursive/flint-v1.0:free",
       "google/gemma-4-26b-a4b-it:free",
       "google/gemma-4-31b-it:free",
]

for model in MODELS:
    print(f"--- {model} ---")
    try:
        llm = ChatOpenAI(
            model=model,
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.3,
            timeout=60,
        )
        r = llm.invoke([HumanMessage(content="Say OK")])
        print(f"✅ {r.content[:50]}\n")
    except Exception as e:
        print(f"❌ {type(e).__name__}: {str(e)[:150]}\n")