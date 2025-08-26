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
    level=logging.INFO,  # DEBUG for more detail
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

        # Prompt for tool selection (multi-step, few-shot examples)
        self.selector_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a routing controller.
You may break the query into multiple steps if needed.
Choose tools from: web_search, calculator, ask_docs, gsm8k_solver, no_tool.

Return a JSON list of steps: [{"tool": "<tool_name>", "why": "<reason>"}]

Rules:
- Arithmetic → calculator
- Grade-school math → gsm8k_solver
- Local docs → ask_docs
- Factual/general knowledge → web_search
- Simple chat → no_tool
"""),
            ("human", "User query: {q}")
        ])

    def choose_tools(self, q: str) -> List[Dict[str, Any]]:
        """Decide which tools to use for a query."""
        # Fast path: simple arithmetic
        if re.fullmatch(r"[\\d\\s\\+\\-\\*\\/\\(\\)\\.\\^]+", q.strip()):
            logger.info(f"Query='{q}' → Tool=calculator (Regex arithmetic match)")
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

        # Default fallback
        logger.info(f"Query='{q}' → Tool=web_search (Fallback)")
        return [{"tool": "web_search", "why": "Fallback to web_search"}]

    def _is_low_confidence(self, answer: str) -> bool:
        """Determine if local model output is low confidence."""
        if not answer or len(answer.strip()) < 5:
            return True
        low_confidence_phrases = ["I don't know", "cannot answer", "unknown"]
        if any(p in answer.lower() for p in low_confidence_phrases):
            return True
        return False

    def answer(self, q: str) -> str:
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
                # Step 1: Local model inference for ask_docs or web_search
                if tool in ("ask_docs", "web_search"):
                    local_output = tool_obj.run(q if idx == 1 else final_answer)

                    # Step 2: Check confidence
                    if self._is_low_confidence(local_output) and tool == "web_search":
                        logger.info(f"[Step {idx}] Local output low confidence, calling web search fallback.")
                        web_context = self.tools['web_search'].run(q)
                        local_output += "\n\nWeb info:\n" + web_context

                    # Step 3: Summarize output via LLM
                    synth = ChatPromptTemplate.from_messages([
                        ("system", "Summarize the tool output into a clean, concise answer."),
                        ("human", "Question: {q}\nTool context:\n{ctx}\nWrite the best final answer:")
                    ])
                    final_answer = (synth | self.llm).invoke({"q": q, "ctx": local_output}).content
                    logger.info(f"[Step {idx}] Tool={tool} → synthesized answer.")

                else:
                    # Calculator or GSM8k
                    final_answer = tool_obj.run(q if idx == 1 else final_answer)
                    logger.info(f"[Step {idx}] Tool={tool} → result={final_answer}")

            except Exception as e:
                logger.error(f"[Step {idx}] Tool '{tool}' failed. Error={e}")
                fallback_prompt = ChatPromptTemplate.from_messages([
                    ("system", "Tool failed, try answering with your own knowledge."),
                    ("human", "{q}")
                ])
                final_answer = (fallback_prompt | self.llm).invoke({"q": q}).content
                return f"Answer: {final_answer}"

        return f"Answer: {final_answer}" if final_answer else "Answer: No result."

