import os
import streamlit as st
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from openai import OpenAI
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

client = OpenAI(
    api_key=os.getenv("NEBIUS_API_KEY"),
    base_url="https://api.studio.nebius.com/v1/"
)

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

ef = SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_collection("startups", embedding_function=ef)

def retrieve(query, n=10):
    results = collection.query(query_texts=[query], n_results=n)
    startups = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        startups.append({
            "name": meta["name"],
            "category": meta["category"],
            "source": meta["source"],
            "description": doc,
            "similarity": round((1 - dist) * 100, 1)
        })
    return startups

def ask_llm(prompt):
    response = client.chat.completions.create(
        model="Qwen/Qwen3-32B",
        max_tokens=1500,
        temperature=0.7,
        extra_body={"enable_thinking": False},
        messages=[
            {"role": "system", "content": "You are a brutal but fair startup advisor. Never use emojis. Never show your thinking. Only output the final formatted response."},
            {"role": "user", "content": prompt}
        ]
    )
    content = response.choices[0].message.content
    if "<think>" in content:
        content = content.split("</think>")[-1].strip()
    return content

def search_reddit(query):
    results = tavily.search(
        query=f"reddit {query} opinions thoughts",
        search_depth="advanced",
        max_results=8,
        include_domains=["reddit.com", "quora.com"]
    )
    posts = []
    for r in results.get("results", []):
        posts.append({
            "title": r.get("title", ""),
            "content": r.get("content", ""),
            "url": r.get("url", "")
        })
    return posts

st.set_page_config(page_title="blueprint", page_icon="", layout="wide")

st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.stDeployButton {display: none;}
[data-testid="stToolbar"] {display: none;}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #F7F6F3;
    color: #1A1A1A;
}

.stApp {
    background-color: #F7F6F3;
}

p, span, div, label, h1, h2, h3, h4, h5, h6 {
    color: #1A1A1A;
}

.hero {
    padding: 60px 0 40px 0;
    text-align: center;
}

.hero h1 {
    font-size: 3.2rem;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #1A1A1A;
    margin-bottom: 12px;
    line-height: 1.1;
}

.hero p {
    font-size: 1.1rem;
    color: #4B4B4B;
    margin-bottom: 0;
}

.corpus-badge {
    display: inline-block;
    background: #1A1A1A;
    color: #F7F6F3 !important;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    padding: 4px 14px;
    border-radius: 999px;
    margin-bottom: 20px;
    text-transform: uppercase;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    border-bottom: 1px solid #E5E4E0;
    background: transparent;
    justify-content: center;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border: none;
    color: #6B6B6B;
    font-size: 0.95rem;
    font-weight: 500;
    padding: 12px 28px;
    border-radius: 0;
}

.stTabs [aria-selected="true"] {
    color: #1A1A1A !important;
    border-bottom: 2px solid #1A1A1A !important;
    font-weight: 700;
}

.stTextInput input {
    background-color: #FFFFFF !important;
    color: #1A1A1A !important;
    border: 1.5px solid #E5E4E0 !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
    font-size: 1rem !important;
}

.stTextInput input:focus {
    border-color: #1A1A1A !important;
    box-shadow: none !important;
}

.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #1A1A1A !important;
    border: 1.5px solid #E5E4E0 !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
    font-size: 1rem !important;
}

.stTextArea textarea:focus {
    border-color: #1A1A1A !important;
    box-shadow: none !important;
}

div[data-baseweb="textarea"] {
    background-color: #FFFFFF !important;
}

div[data-baseweb="textarea"] textarea {
    background-color: #FFFFFF !important;
    color: #1A1A1A !important;
}

label {
    color: #1A1A1A !important;
    font-weight: 500 !important;
}

.stSelectbox > div > div {
    background: #FFFFFF !important;
    border: 1.5px solid #E5E4E0 !important;
    border-radius: 10px !important;
    color: #1A1A1A !important;
}

[data-baseweb="select"] * {
    color: #1A1A1A !important;
    background-color: #FFFFFF !important;
}

[data-baseweb="popover"] * {
    color: #1A1A1A !important;
    background-color: #FFFFFF !important;
}

.stButton > button {
    background: #1A1A1A;
    color: #F7F6F3 !important;
    border: none;
    border-radius: 999px;
    padding: 12px 28px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.2s;
}

.stButton > button p {
    color: #F7F6F3 !important;
}

.stButton > button:hover {
    opacity: 0.85;
    background: #1A1A1A;
    color: #F7F6F3 !important;
}

.card {
    background: #FFFFFF;
    border: 1.5px solid #E5E4E0;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 16px;
    color: #1A1A1A;
}

.card p, .card span, .card div, .card li, .card pre {
    color: #1A1A1A !important;
}

.section-title {
    font-weight: 700;
    color: #1A1A1A;
    margin: 32px 0 12px 0;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.75rem;
}

.tag {
    display: inline-block;
    background: #F0EFEB;
    color: #1A1A1A !important;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    margin-right: 6px;
}

.startup-row {
    background: #FFFFFF;
    border: 1.5px solid #E5E4E0;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.startup-name {
    font-weight: 600;
    color: #1A1A1A;
    font-size: 0.95rem;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1.5px solid #E5E4E0;
    border-radius: 16px;
    padding: 20px 24px;
}

[data-testid="stMetricLabel"] {
    font-size: 0.7rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #6B6B6B !important;
}

[data-testid="stMetricValue"] {
    font-size: 2rem !important;
    font-weight: 800 !important;
    color: #1A1A1A !important;
}

.stExpander {
    background: #FFFFFF;
    border: 1.5px solid #E5E4E0 !important;
    border-radius: 12px;
    margin-bottom: 8px;
}

.stSpinner > div {
    color: #1A1A1A !important;
}

.chat-user {
    background: #F0EFEB;
    border: 1.5px solid #E5E4E0;
    border-radius: 16px;
    padding: 16px 20px;
    margin-bottom: 10px;
    color: #1A1A1A;
}

small {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <div class="corpus-badge">37065 real startups indexed</div>
    <h1>blueprint.</h1>
    <p>Your blueprint before you build.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Generate Ideas", "Grade My Idea", "Has It Been Built?", "Public Opinion"])

with tab1:
    st.markdown("<div class='section-title'>Tell us about yourself</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        skills = st.text_input("Your skills", placeholder="e.g. Python design marketing")
    with col2:
        interests = st.text_input("Your interests", placeholder="e.g. sports education crypto")
    extra = st.text_area(
        "Anything else you want to add?",
        placeholder="e.g. I want something I can build in 2 weeks. I prefer B2B. I am based in SF.",
        height=100
    )
    experience = st.selectbox("Experience level", ["Beginner", "Intermediate", "Advanced"])

    if st.button("Generate Ideas", key="btn_gen") and skills and interests:
        with st.spinner("Searching the startup ecosystem..."):
            search_query = f"{skills} {interests} startup"
            startups = retrieve(search_query, n=15)
            categories = list(set([s["category"] for s in startups]))

        prompt = f"""A founder has these skills: {skills}
Interests: {interests}, Experience: {experience}
Additional context: {extra}
Existing startups in related areas: {[s['name'] for s in startups[:8]]}
Categories already covered: {categories[:5]}

Generate 5 specific startup ideas that match their skills and interests and are NOT already covered by the existing startups above.
Do not use any emojis. Do not use any hyphens.

Format EXACTLY like this for each idea:

IDEA: [Name]
Problem: one sentence
Target User: who specifically
What It Uses: which of their skills
Why Now: one sentence
Competition Level: Low / Medium / High

"""

        with st.spinner("Generating ideas..."):
            ideas = ask_llm(prompt)

        st.markdown("<div class='section-title'>Your personalized ideas</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='card'><pre style='white-space: pre-wrap; font-family: inherit; color: #1A1A1A; margin: 0;'>{ideas}</pre></div>",
            unsafe_allow_html=True
        )

        st.markdown("<div class='section-title'>Startups retrieved from corpus</div>", unsafe_allow_html=True)
        for s in startups[:5]:
            st.markdown(f"""
            <div class='startup-row'>
                <span class='startup-name'>{s['name']}</span>
                <span class='tag'>{s['category']}</span>
            </div>
            """, unsafe_allow_html=True)

with tab2:
    st.markdown("<div class='section-title'>What are you building?</div>", unsafe_allow_html=True)
    idea = st.text_input(
        "Describe your idea",
        placeholder="e.g. An AI coach that helps students prep for AP exams",
        key="grade"
    )

    if st.button("Grade It", key="btn_grade") and idea:
        with st.spinner("Running viability analysis..."):
            startups = retrieve(idea, n=10)

        prompt = f"""You are a brutal startup investor. Grade this idea: "{idea}"
Context: similar startups exist: {[s['name'] for s in startups[:5]]}
Do not use any emojis. Do not use any hyphens.

Format EXACTLY like this:

OVERALL GRADE: [A/B/C/D/F]
One sentence verdict.

SCORECARD
Market Size: X/10 one sentence why
Timing: X/10 one sentence why
Execution Difficulty: X/10 one sentence why (10 = very hard)
Monetization Potential: X/10 one sentence why
Defensibility: X/10 one sentence why

TOP 3 WEAKNESSES
1. Weakness 1
2. Weakness 2
3. Weakness 3

HOW TO MAKE IT BETTER
1. Improvement 1
2. Improvement 2
3. Improvement 3

Be specific and direct. No generic advice."""

        with st.spinner("Generating grade..."):
            grade = ask_llm(prompt)

        st.markdown("<div class='section-title'>Your scorecard</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='card'><pre style='white-space: pre-wrap; font-family: inherit; color: #1A1A1A; margin: 0;'>{grade}</pre></div>",
            unsafe_allow_html=True
        )

with tab3:
    st.markdown("<div class='section-title'>Describe your startup idea</div>", unsafe_allow_html=True)
    query = st.text_input(
        "What do you want to build?",
        placeholder="e.g. AI tutor for high school students",
        key="exists"
    )

    if st.button("Search the ecosystem", key="btn_exists") and query:
        with st.spinner("Searching 37065 startups..."):
            startups = retrieve(query, n=10)
            top_similarity = startups[0]["similarity"] if startups else 0
            novelty = max(1, min(10, round(10 - (top_similarity / 10))))
            competition_label = "Low" if novelty >= 7 else "Medium" if novelty >= 4 else "High"

        col1, col2, col3 = st.columns(3)
        col1.metric("Novelty Score", f"{novelty}/10")
        col2.metric("Top Match", f"{top_similarity}%")
        col3.metric("Competition", competition_label)

        st.caption("Based on startups indexed through 2024. Always verify against current sources.")

        st.markdown("<div class='section-title'>Similar startups found</div>", unsafe_allow_html=True)
        for s in startups:
            with st.expander(f"{s['name']}  {s['similarity']}% similar  {s['category']}"):
                st.write(s["description"])
                st.markdown(f"<span class='tag'>{s['source'].upper()}</span>", unsafe_allow_html=True)

        prompt = f"""A founder wants to build: "{query}"
We found these similar startups from 37065 real companies: {[s['name'] for s in startups[:5]]}
Novelty score: {novelty}/10
Do not use any emojis. Do not use any hyphens.

Format like this:

SPACE ANALYSIS
3 sentences on how crowded this space is. Be specific.

PIVOT SUGGESTIONS
1. Pivot 1: specific differentiated angle
2. Pivot 2: specific differentiated angle
3. Pivot 3: specific differentiated angle"""

        with st.spinner("Generating analysis..."):
            analysis = ask_llm(prompt)

        st.markdown("<div class='section-title'>Analysis</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='card'><pre style='white-space: pre-wrap; font-family: inherit; color: #1A1A1A; margin: 0;'>{analysis}</pre></div>",
            unsafe_allow_html=True
        )

with tab4:
    st.markdown("<div class='section-title'>What would you like to ask the public?</div>", unsafe_allow_html=True)
    st.caption("Grounded in real Reddit and Quora discussions. Not AI opinions.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "reddit_context" not in st.session_state:
        st.session_state.reddit_context = []
    if "opinion_initialized" not in st.session_state:
        st.session_state.opinion_initialized = False
    if "last_idea_input" not in st.session_state:
        st.session_state.last_idea_input = ""

    idea_input = st.text_input(
        "Ask the public",
        placeholder="e.g. What do people think about AI tutors for students?",
        key="opinion_idea",
        label_visibility="collapsed"
    )

    if idea_input and idea_input != st.session_state.last_idea_input:
        st.session_state.last_idea_input = idea_input
        st.session_state.opinion_initialized = False

    if idea_input and not st.session_state.opinion_initialized:
        with st.spinner("Searching Reddit and Quora..."):
            posts = search_reddit(idea_input)
            st.session_state.reddit_context = posts
            st.session_state.chat_history = []
            st.session_state.opinion_initialized = True

            context_text = "\n\n".join([
                f"Title: {p['title']}\nContent: {p['content'][:500]}"
                for p in posts
            ])

            prompt = f"""You are analyzing public opinion about: "{idea_input}"

Based on these real Reddit and Quora posts:
{context_text}

Give a comprehensive analysis. Do not use emojis. Do not use hyphens.

Format EXACTLY like this:

OVERALL SENTIMENT
2 to 3 sentences on what people generally think.

WHAT PEOPLE LOVE
1. Point 1
2. Point 2
3. Point 3

WHAT PEOPLE DOUBT
1. Point 1
2. Point 2
3. Point 3

DEMAND SIGNALS
1. Point 1 (evidence of real demand)
2. Point 2

KEY INSIGHT
One sentence on the most important thing a founder should know."""

            response = ask_llm(prompt)
            st.session_state.chat_history.append({"role": "assistant", "content": response})

    if st.button("Reset", key="btn_reset_opinion"):
        st.session_state.chat_history = []
        st.session_state.reddit_context = []
        st.session_state.opinion_initialized = False
        st.session_state.last_idea_input = ""
        st.rerun()

    if st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            if msg["role"] == "assistant":
                st.markdown(
                    f"<div class='card'><pre style='white-space: pre-wrap; font-family: inherit; color: #1A1A1A; margin: 0;'>{msg['content']}</pre></div>",
                    unsafe_allow_html=True
                )
            elif msg["role"] == "user":
                st.markdown(f"<div class='chat-user'><b>You:</b> {msg['content']}</div>", unsafe_allow_html=True)

        st.markdown("<div class='section-title'>Ask a follow up</div>", unsafe_allow_html=True)
        user_msg = st.text_input(
            "Follow up",
            placeholder="e.g. What do people hate most about this?",
            key="chat_input",
            label_visibility="collapsed"
        )

        if st.button("Send", key="btn_send") and user_msg:
            context_text = "\n\n".join([
                f"Title: {p['title']}\nContent: {p['content'][:500]}"
                for p in st.session_state.reddit_context
            ])

            prompt = f"""You are analyzing public opinion based on real Reddit and Quora posts.

Retrieved posts:
{context_text}

Previous conversation:
{[m for m in st.session_state.chat_history if m["role"] in ["user", "assistant"]]}

User question: {user_msg}

Answer based ONLY on the retrieved posts. Do not use emojis. Do not use hyphens. Be direct and specific."""

            with st.spinner("Thinking..."):
                response = ask_llm(prompt)

            st.session_state.chat_history.append({"role": "user", "content": user_msg})
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.rerun()