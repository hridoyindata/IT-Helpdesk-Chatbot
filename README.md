# IT Helpdesk Chatbot

A chatbot built with Python and scikit-learn that answers common IT support questions. It matches whatever the user types against a knowledge base using TF-IDF and cosine similarity, no external API and no API key needed, so it runs completely offline.

## Features

- Chat interface built with Streamlit
- Covers 18 common IT topics: passwords, wifi, printers, email, VPN, slow computers, crashes, audio, displays, updates, storage, phishing, meetings, backups, hardware requests and small talk
- Understands different phrasings of the same question, not just exact matches
- Shows which intent it matched and the confidence score under every reply
- Falls back gracefully when it does not know something
- Teach the bot: add new questions and answers from the sidebar and it saves them permanently to the knowledge base
- Adjustable confidence threshold from the sidebar
- Clear chat button

## How it works

Every example question in knowledge_base.json is turned into a TF-IDF vector using unigrams and bigrams. When a user sends a message, the message is vectorised the same way and compared to every example using cosine similarity. The intent with the highest score wins, as long as it clears the confidence threshold. If nothing clears it, the bot admits it does not know and suggests the teach feature.

## Requirements

Python 3.10 or newer. Check with:

```
python --version
```

## Setup on Windows

Open Command Prompt inside the project folder, then run these one at a time:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Setup on Mac or Linux

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run the app

```
streamlit run app.py
```

The app opens in your browser at http://localhost:8501. Press Ctrl+C in the terminal to stop it.

## Things to try

- "I forgot my password and cant log in"
- "the wifi keeps dropping every few minutes"
- "my second monitor is not detected"
- "i clicked a link in a suspicious email"
- "i deleted a file by accident, can i get it back"

## Customise it

All the knowledge lives in knowledge_base.json. Each intent has a tag, a list of patterns (example ways of asking) and a list of responses. Add more patterns to make matching stronger, add new intents to cover new topics, or swap the whole file out to turn this into a chatbot for any other domain like a restaurant, a gym or a university helpdesk. You can also add answers without touching the file at all by using the Teach the bot form in the sidebar.


```

## Built with

Python, Streamlit, scikit-learn
