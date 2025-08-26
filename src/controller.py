import os, json, re, logging
from typing import Dict, Any, List
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate
from .tools.web_search import get_web_search_tool
from .tools.calculator import get_calculator_tool
from .tools.rag import get_rag_tool
from .tools.gsm8k_solver import get_gsm8k_tool

# --- Logging Config ---
logging.basicConfig(
    level=logging.INFO,  # change to DEBUG for more detail
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ControllerAgent")

CONTROLLER_MODEL = os.getenv("CONTROLLER_MODEL", "phi3:3.8b")


class ControllerAgent:
    def __init__(self):
        self.llm = ChatOllama(model=CONTROLLER_MODEL, temperature=0)
        self.tools = {
            "web_search": get_web_search_tool(),
            "calculator": get_calculator_tool(),
            "ask_docs": get_rag_tool(),
            "gsm8k_solver": get_gsm8k_tool(),
        }

        # Updated prompt → multi-step + few-shot examples
        self.selector_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a routing controller.
You may break the query into multiple steps if needed.
For each step, choose the best tool from: web_search, calculator, ask_docs, gsm8k_solver, no_tool.

Return a JSON list of steps, each with:
{{"tool": "<tool_name>", "why": "<reason>"}}

Rules:
- Pure arithmetic → calculator
- Grade-school math word problems → gsm8k_solver
- Uploaded/local docs → ask_docs
- Current/factual knowledge → web_search
- Trivial chat or greetings → no_tool

### Examples ###
Q: "What is 2+2?"
A: [{{"tool": "no_tool", "why": "Trivial arithmetic, can answer directly"}}]

Q: "From my PDF notes, find when calculus was invented, then subtract that year from 2025."
A: [
  {{"tool": "ask_docs", "why": "Retrieve invention year from notes"}},
  {{"tool": "calculator", "why": "Subtract invention year from 2025"}}
]

Q: "What is the capital of France?"
A: [{{"tool": "web_search", "why": "General factual knowledge"}}]

Q: "Hello, how are you?"
A: [{{"tool": "no_tool", "why": "Simple conversational response"}}]
"""),
            ("human", "User query: {q}")
        ])

    def choose_tools(self, q: str) -> List[Dict[str, Any]]:
        """Decide which tools (possibly multiple) to use for a query."""

        # Fast path regex for simple arithmetic
        if re.fullmatch(r"[\d\s\+\-\*\/\(\)\.^]+", q.strip()):
            logger.info(f"Query='{q}' → Tool=calculator (Reason=regex arithmetic match)")
            return [{"tool": "calculator", "why": "Detected arithmetic expression"}]

        raw = (self.selector_prompt | self.llm).invoke({"q": q}).content.strip()
        try:
            steps = json.loads(raw)
            if isinstance(steps, dict):
                steps = [steps]
            valid_steps = []
            for s in steps:
                tool = s.get("tool")
                if tool in self.tools or tool == "no_tool":
                    logger.info(f"Query='{q}' → Step Tool={tool} (Reason={s['why']})")
                    valid_steps.append(s)
            if valid_steps:
                return valid_steps
        except Exception:
            logger.warning(f"Query='{q}' → Failed to parse controller output: {raw}")

        # fallback → web search
        logger.info(f"Query='{q}' → Tool=web_search (Reason=fallback)")
        return [{"tool": "web_search", "why": "Fallback to web_search"}]

    def answer(self, q: str) -> str:
        """
        Answer the query:
        1. Try direct inference with Phi-3 (fast path).
        2. If model is unsure (returns 'UNKNOWN'), run tool routing.
        """
        # --- Fast path direct inference ---
        try:
            quick_prompt = ChatPromptTemplate.from_messages([
                ("system", "Answer the question briefly. "
                           "If you are not confident or it's outside knowledge, reply exactly with 'UNKNOWN'."),
                ("human", "{q}")
            ])
            quick_answer = (quick_prompt | self.llm).invoke({"q": q}).content.strip()

            if quick_answer and quick_answer.upper() != "UNKNOWN":
                logger.info(f"[FastPath] Local model answered directly → {quick_answer}")
                return f"Answer: {quick_answer}"
        except Exception as e:
            logger.warning(f"[FastPath] Direct inference failed, falling back. Error={e}")

        # --- Normal tool routing ---
        steps = self.choose_tools(q)
        context, final_answer = None, None

        for idx, step in enumerate(steps, start=1):
            tool, reason = step["tool"], step["why"]
            logger.info(f"[Step {idx}] Tool={tool} (Reason={reason})")

            if tool == "no_tool":
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "Answer briefly and accurately."),
                    ("human", "{q}")
                ])
                final_answer = (prompt | self.llm).invoke({"q": q}).content
                logger.info(f"[Step {idx}] Direct answer → {final_answer[:80]}...")
                return f"Answer: {final_answer}"

            if tool not in self.tools:
                logger.error(f"[Step {idx}] No suitable tool found: {tool}")
                return "Answer: No suitable tool found."

            tool_obj = self.tools[tool]
            try:
                if tool in ("ask_docs", "web_search"):
                    context = tool_obj.run(q if idx == 1 else final_answer)
                    synth = ChatPromptTemplate.from_messages([
                        ("system", "Summarize the tool output into a clean, concise response. Preserve citations if provided."),
                        ("human", "Question: {q}\n\nTool context:\n{ctx}\n\nWrite the best final answer:")
                    ])
                    final_answer = (synth | self.llm).invoke({"q": q, "ctx": context}).content
                    logger.info(f"[Step {idx}] Tool={tool} → synthesized answer.")
                else:
                    final_answer = tool_obj.run(q if idx == 1 else final_answer)
                    logger.info(f"[Step {idx}] Tool={tool} → result={final_answer}")
            except Exception as e:
                logger.error(f"[Step {idx}] Tool '{tool}' failed. Error={e}")
                # Error recovery → fallback to direct LLM
                fallback_prompt = ChatPromptTemplate.from_messages([
                    ("system", "Tool failed, but try answering with your own knowledge."),
                    ("human", "{q}")
                ])
                final_answer = (fallback_prompt | self.llm).invoke({"q": q}).content
                return f"Answer: {final_answer}"

        return f"Answer: {final_answer}" if final_answer else "Answer: No result."
