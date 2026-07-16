import json
import random
from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = Path(__file__).parent / "knowledge_base.json"

FALLBACKS = [
    "I am not sure about that one. Try describing the problem differently, or teach me the answer from the sidebar.",
    "That is outside what I know right now. You can rephrase it, or add the answer yourself using the Teach the bot form in the sidebar.",
    "I do not have an answer for that yet. If you know it, teach it to me in the sidebar and I will remember it.",
]


def load_knowledge_base():
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_knowledge_base(kb):
    with open(KB_PATH, "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2)


def build_index(kb):
    patterns = []
    intent_tags = []
    for intent in kb["intents"]:
        for pattern in intent["patterns"]:
            patterns.append(pattern.lower())
            intent_tags.append(intent["tag"])
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(patterns)
    return vectorizer, matrix, intent_tags


def get_response(message, kb, vectorizer, matrix, intent_tags, threshold):
    query = vectorizer.transform([message.lower()])
    scores = cosine_similarity(query, matrix).flatten()
    best = int(scores.argmax())
    confidence = float(scores[best])

    if confidence < threshold:
        return random.choice(FALLBACKS), None, confidence

    tag = intent_tags[best]
    for intent in kb["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"]), tag, confidence
    return random.choice(FALLBACKS), None, confidence


def main():
    st.set_page_config(page_title="IT Helpdesk Chatbot", page_icon="💬")

    st.title("IT Helpdesk Chatbot")
    st.write("Ask about passwords, wifi, printers, email, VPN, slow computers and other common IT problems.")

    kb = load_knowledge_base()
    vectorizer, matrix, intent_tags = build_index(kb)

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider("Match confidence threshold", 0.10, 0.90, 0.30, 0.05)
        st.caption("Lower this if the bot says it does not understand too often.")

        st.header("Teach the bot")
        with st.form("teach_form", clear_on_submit=True):
            new_question = st.text_input("Question")
            new_answer = st.text_area("Answer")
            saved = st.form_submit_button("Save")
        if saved:
            if new_question.strip() and new_answer.strip():
                kb["intents"].append(
                    {
                        "tag": f"custom_{len(kb['intents'])}",
                        "patterns": [new_question.strip()],
                        "responses": [new_answer.strip()],
                    }
                )
                save_knowledge_base(kb)
                vectorizer, matrix, intent_tags = build_index(kb)
                st.success("Saved. The bot knows this now.")
            else:
                st.warning("Fill in both the question and the answer.")

        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi, I am the IT helpdesk bot. What can I help you with today?",
                "meta": None,
            }
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("meta"):
                st.caption(message["meta"])

    prompt = st.chat_input("Describe your problem")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt, "meta": None})
        with st.chat_message("user"):
            st.write(prompt)

        reply, tag, confidence = get_response(prompt, kb, vectorizer, matrix, intent_tags, threshold)
        if tag:
            meta = f"matched intent: {tag} ({confidence:.0%} confidence)"
        else:
            meta = f"no confident match (best score {confidence:.0%})"

        st.session_state.messages.append({"role": "assistant", "content": reply, "meta": meta})
        with st.chat_message("assistant"):
            st.write(reply)
            st.caption(meta)


if __name__ == "__main__":
    main()
