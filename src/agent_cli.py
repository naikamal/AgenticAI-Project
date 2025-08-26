import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import argparse
from .controller import ControllerAgent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ask", type=str, help="Ask a single question and exit.")
    args = ap.parse_args()

    agent = ControllerAgent()

    if args.ask:
        print(agent.answer(args.ask))
        return

    print("Tool-Calling Agent. Type 'exit' to quit.\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"exit","quit"}:
            break
        ans = agent.answer(q)
        print(f"Agent: {ans}\n")

if __name__ == "__main__":
    main()

