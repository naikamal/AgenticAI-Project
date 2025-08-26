# Tool-Calling AI Agent (LangChain + Ollama)

Starter project for a LangChain AI agent that can call tools (web search, calculator, doc Q&A, GSM8k solver).

## Setup
```bash
sudo apt update && sudo apt install -y python3-venv build-essential
curl -fsSL https://ollama.com/install.sh | sh

# Example models
ollama pull phi3:3.8b
ollama pull deepseek-r1:1.5b

# Project setup
cd tool_agent_starter
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Edit `.env` to choose models.
