# AI Content Pipeline

A small Python practice project that demonstrates a pure AI workflow. It does
not use LangChain, LangGraph, or an autonomous agent framework.

The command-line script includes a sample article about a May 2026 Xi-Trump
meeting. The web interface asks the user to paste an article, then automatically
runs three workflow patterns:

1. Prompt chaining: extract key facts from the article with one LLM call.
2. Parallelization: generate a tweet/X post, LinkedIn post, and concise summary
   at the same time with `asyncio.gather`.
3. Evaluator/optimizer: score all three outputs and select the best one with a
   final LLM call.

## Files

- `main.py` - the full async workflow
- `app.py` - an easy Streamlit interface
- `requirements.txt` - Python dependencies
- `.env.example` - environment variable template
- `README.md` - setup and run instructions

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create your local `.env` file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Then edit `.env`:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4.1-mini
```

## Run The Interface

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints in your terminal. Paste article text
into the input box and the workflow runs automatically. The interface uses fixed
workflow functions only; it does not use agents.

## Run The CLI

```bash
python main.py
```

The final printed JSON includes:

- extracted facts
- all three generated outputs
- quality scores
- selected best output
- explanation for why it was chosen

## Notes

The code intentionally stays simple. JSON parsing is validated, the concurrent
step uses `async/await`, and the comments in `main.py` call out where each
workflow pattern appears.
