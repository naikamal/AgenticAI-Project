import numexpr as ne
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class CalcInput(BaseModel):
    expression: str = Field(
        ...,
        description="Arithmetic expression, e.g., '20*45 - 30/5'."
    )

def _calc(expression: str) -> str:
    """
    Evaluate a basic arithmetic expression using numexpr.
    Supports +, -, *, /, **, and parentheses.
    """
    try:
        print(f"[Calculator] Evaluating expression: {expression}")  # Debug log
        val = ne.evaluate(expression)
        # Handle numpy scalar types returned by numexpr
        result = str(val.item() if hasattr(val, "item") else val)
        print(f"[Calculator] Result: {result}")  # Debug log
        return result
    except Exception as e:
        print(f"[Calculator] Error evaluating: {expression} | Error={e}")  # Debug log
        return f"Error evaluating expression: {e}"

def get_calculator_tool() -> StructuredTool:
    """
    Returns a StructuredTool for arithmetic calculations.
    """
    return StructuredTool.from_function(
        func=_calc,
        name="calculator",
        description="Evaluate basic arithmetic (+, -, *, /, **, parentheses).",
        args_schema=CalcInput,
        return_direct=False,
    )

