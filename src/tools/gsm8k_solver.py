# Placeholder GSM8k solver

import os, re
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

MATH_MODEL = os.getenv("MATH_MODEL", "deepseek-r1:1.5b")

def solve_gsm8k(problem: str) -> str:
    model = ChatOllama(model=MATH_MODEL, temperature=0.2)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a careful math tutor. Solve step by step, then output only the final numeric answer on the last line as 'answer: <number>'."),
        ("human", "{q}")
    ])
    text = (prompt | model).invoke({"q": problem}).content
    m = re.search(r"answer:\s*([\-]?\d+(?:[\.,]\d+)*)", text.lower())
    return m.group(1) if m else text

class GSMInput(BaseModel):
    problem: str = Field(..., description="A grade-school math word problem.")

def get_gsm8k_tool() -> StructuredTool:
    return StructuredTool.from_function(
        name="gsm8k_solver",
        description="Solve GSM8k-style math word problems. Returns only the numeric answer string.",
        func=solve_gsm8k,
        args_schema=GSMInput,
    )

