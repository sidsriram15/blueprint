# blueprint.


Most founders spend months building something that already exists, or chase ideas with no real demand. blueprint fixes that.

It searches 37,065 real startups and live Reddit discussions to give you evidence before you commit to an idea.

---

## Features

**Generate Ideas**
Enter your skills and interests. Get 5 personalized startup ideas grounded in what is actually missing from the market.

**Grade My Idea**
A brutal honest scorecard. Market size, timing, execution difficulty, monetization potential, defensibility. Letter grade included.

**Has It Been Built?**
Semantic search across 37,065 real companies. Returns a novelty score, competition level, and closest competitors with similarity percentages.

**Public Opinion**
A chatbot grounded in live Reddit and Quora posts. Find out what real people think about your idea before you build it.

---

## How It Works

blueprint is built on a RAG pipeline:

1. 37,065 startup documents embedded and stored in a Chroma vector database
2. User submits an idea, system retrieves the most semantically similar startups
3. Retrieved context passed to an LLM to generate grounded answers
4. Public Opinion tab searches Reddit and Quora live via Tavily

Every answer is grounded in retrieved evidence. Nothing is made up.

---

## Tech Stack

| Layer | Tool |
|-------|------|
| Vector store | Chroma |
| Embeddings | all-MiniLM-L6-v2 |
| LLM | Qwen3-32B via Nebius |
| Live search | Tavily API |
| Frontend | Streamlit |
| Data | pandas |

---

## Corpus

| Source | Size |
|--------|------|
| Y Combinator (2012 to 2024) | 4,522 companies |
| Product Hunt (2020 to 2022) | 32,572 products |
| Total | 37,065 documents |

---

## Setup

```bash
git clone https://github.com/sidsriram15/blueprint.git
cd blueprint
pip3 install -r requirements.txt
```

Create a `.env` file:

NEBIUS_API_KEY=your_key

TAVILY_API_KEY=your_key

Build the database (one time):

```bash
python3 ingest.py
python3 embed.py
```

Run:

```bash
python3 -m streamlit run app.py
```

---

## Limitations

Startup corpus covers through 2024. Public Opinion tab is always live. Novelty scores are heuristic based on cosine similarity, not ground truth.

---

*Built as part of the Mastering Agentic AI Bootcamp by The Gen Academy.*
