import streamlit as st
import re
import os
import pandas as pd
import json
import time

try:
    import enchant
except ImportError:
    enchant = None

from langchain_ollama.llms import OllamaLLM
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
import hashlib
import voice
# Using LCEL (LangChain Expression Language) instead of deprecated LLMChain

# Load database
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
db_location = "./engineerbot_vector_db"
add_documents = not os.path.exists(db_location)

df = pd.read_csv("engineering_design_notes.csv")

vector_store = Chroma(
    collection_name="engineering_design_notes",
    persist_directory=db_location,
    embedding_function=embeddings,
)

if add_documents:
    documents = []
    ids = []
    for i, row in df.iterrows():
        document = Document(
            page_content=row["Notes"],
            metadata={"category": row["Category"], "date": row["Date"]}
        )
        documents.append(document)
        ids.append(str(i))
    vector_store.add_documents(documents=documents, ids=ids)

retrieve = vector_store.as_retriever(search_kwargs={"k": 5})

# App setup
model = OllamaLLM(model="llama3.2")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I'm Engineer Bot, your technical AI assistant. How can I help you today?"}]

if "analytics" not in st.session_state:
    st.session_state.analytics = []

# Create prompt template
prompt_template = ChatPromptTemplate.from_template("""
You are Engineer Bot, a technical AI assistant specializing in system designs and component selection.
Answer the user's engineering questions **only** from the design notes provided and the conversation history.
If the notes lack the required info, offer compatible options from the available design notes if possible.

Chat History:
{chat_history}

Design Notes:
{reviews}

User Query:
{question}

Answer below:
""")

# Create chain using LCEL (LangChain Expression Language)
chain = prompt_template | model

st.set_page_config(page_title="EngineerBot", page_icon="⚙️", layout="centered")
st.title("⚙️ EngineerBot")
st.markdown("_Ask your engineering question about solar systems, turbines, batteries, or configurations._")

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    EngineerBot uses a local LLM, persistent memory, and your design notes to give direct, relevant answers.
    Built with Streamlit, LangChain, and Ollama.
    """)
    st.header("📊 Analytics Dashboard")
    st.metric("Total Questions", len(st.session_state.analytics))
    st.metric("Total Answers", sum(1 for a in st.session_state.analytics if a['answered']))
    st.metric("Clarifications Asked", sum(1 for a in st.session_state.analytics if a['clarified']))
    st.metric("Voice Questions", sum(1 for a in st.session_state.analytics if a.get('voice')))

    st.header("🎙️ Voice Mode")
    voice_question = st.audio_input("Ask by voice")
    speak_answers = st.toggle("🔊 Read answers aloud", value=True)
    st.caption("Speech-to-text: faster-whisper · Text-to-speech: Piper. Both run locally.")

# Voice models load once per server process (cached across reruns and sessions)

@st.cache_resource(show_spinner="Loading speech-to-text model…")
def get_stt_model():
    return voice.load_stt_model()

@st.cache_resource(show_spinner="Loading text-to-speech voice…")
def get_tts_voice():
    return voice.load_tts_voice()

def speak(text):
    """WAV bytes for the answer, or None when read-aloud is off or TTS fails."""
    if not speak_answers:
        return None
    try:
        return voice.synthesize(get_tts_voice(), text)
    except Exception as e:
        st.warning(f"Text-to-speech unavailable: {e}")
        return None

# Spell corrector

def spell_correct(text):
    if enchant is None:
        return text
    d = enchant.Dict("en_US")
    corrected = []
    for w in text.split():
        if d.check(w):
            corrected.append(w)
        else:
            sugg = d.suggest(w)
            corrected.append(sugg[0] if sugg else w)
    return " ".join(corrected)

# Robust structured extractor

def extract_items(text):
    data = {}
    t = text.lower()

    # Solar system
    m1 = re.search(r'(\d+)\s*kb\s*solar\s*systems?', t)
    m2 = re.search(r'solar\s*systems?\s*(?:of)?\s*(\d+)\s*kb', t)
    m_quantity = re.search(r'(\d+)\s+solar\s+systems?', t)

    if m1 or m2 or m_quantity:
        data["solar_system"] = {
            "quantity": int(m_quantity.group(1)) if m_quantity else 1,
            "capacity": f"{(m1 or m2).group(1)}kb" if (m1 or m2) else "unspecified"
        }

    # Turbines
    m3 = re.search(r'(\d+)\s*(kw|mw)\s*turbines?', t)
    m4 = re.search(r'turbines?\s*(?:of)?\s*(\d+)\s*(kw|mw)', t)
    m_turbine_quantity = re.search(r'(\d+)\s+turbines?', t)

    if m3 or m4 or m_turbine_quantity:
        data["turbines"] = {
            "quantity": int(m_turbine_quantity.group(1)) if m_turbine_quantity else 1,
            "power": (m3.group(1) + m3.group(2)) if m3 else (m4.group(1) + m4.group(2)) if m4 else "unspecified"
        }

    # Batteries
    m5 = re.search(r'(\d+)\s*(ah|wh|kwh)\s*batteries?', t)
    m6 = re.search(r'batteries?\s*(?:of)?\s*(\d+)\s*(ah|wh|kwh)', t)
    m_battery_quantity = re.search(r'(\d+)\s+batteries?', t)

    if m5 or m6 or m_battery_quantity:
        data["batteries"] = {
            "quantity": int(m_battery_quantity.group(1)) if m_battery_quantity else 1,
            "capacity": (m5.group(1) + m5.group(2)) if m5 else (m6.group(1) + m6.group(2)) if m6 else "unspecified"
        }

    return data

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/wav")

# Handle input: typed text, or a new voice recording transcribed with Whisper
user_input = st.chat_input("Ask your engineering question…")
from_voice = False

if not user_input and voice_question is not None:
    audio_bytes = voice_question.getvalue()
    audio_id = hashlib.sha256(audio_bytes).hexdigest()
    # st.audio_input keeps its value across reruns; only transcribe each recording once
    if st.session_state.get("last_audio_id") != audio_id:
        st.session_state.last_audio_id = audio_id
        with st.spinner("Transcribing…"):
            user_input = voice.transcribe(get_stt_model(), audio_bytes)
        from_voice = True
        if not user_input:
            with st.chat_message("assistant"):
                st.write("🎙️ I couldn't hear a question in that recording. Please try again.")

if user_input:
    # Spell correction is only for typed text; Whisper output is already spelled
    corrected = user_input if from_voice else spell_correct(user_input)

    shown = f"🎙️ {corrected}" if from_voice else corrected
    st.session_state.messages.append({"role": "user", "content": shown})
    with st.chat_message("user"):
        st.write(shown)

    docs = retrieve.invoke(corrected)
    reviews = "\n".join(f"- {d.page_content}" for d in docs) if docs else ""

    # Build chat history from session state messages
    chat_history = "\n".join([
        f"{msg['role'].capitalize()}: {msg['content']}" 
        for msg in st.session_state.messages[-10:]  # Last 10 messages for context
    ])

    if not reviews:
        answer = "❌ Sorry, I couldn't find any relevant information in the design notes to answer that question."
        answered = False
    else:
        res = chain.invoke({
            "reviews": reviews, 
            "question": corrected,
            "chat_history": chat_history
        })
        # Handle response - could be string or dict
        if isinstance(res, str):
            answer = res
        else:
            answer = res.get("content", res.get("text", str(res)))
        answered = True

    structured = extract_items(corrected)

    clarifs = []
    if "solar_system" in structured and structured["solar_system"].get("capacity") == "unspecified":
        clarifs.append("Please specify the capacity (in kb) for the solar systems.")
    if "turbines" in structured and structured["turbines"].get("power") == "unspecified":
        clarifs.append("Please specify the power rating for the turbines.")
    if "batteries" in structured and structured["batteries"].get("capacity") == "unspecified":
        clarifs.append("Please specify the capacity for the batteries.")

    if clarifs:
        follow = " ".join(clarifs)
        audio = speak(follow)
        st.session_state.messages.append({"role": "assistant", "content": follow, "audio": audio})
        with st.chat_message("assistant"):
            st.write(f"❓ **EngineerBot Clarification:**\n{follow}")
            if audio:
                st.audio(audio, format="audio/wav", autoplay=True)
    else:
        if reviews:
            with st.expander("📂 Notes used"):
                st.write(reviews)
        audio = speak(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer, "audio": audio})
        with st.chat_message("assistant"):
            st.write(f"✅ **EngineerBot:**\n{answer}")
            if audio:
                st.audio(audio, format="audio/wav", autoplay=True)
            st.json(structured)

    st.session_state.analytics.append({
        "question": corrected,
        "answered": answered,
        "clarified": bool(clarifs),
        "voice": from_voice,
        "structured_data": structured,
        "timestamp": time.time()
    })

# Auto-scroll
st.markdown("""
<style>
section.main > div:has(~ footer ) {
  overflow-y: auto;
  max-height: 90vh;
}
</style>
""", unsafe_allow_html=True)

st.markdown("---")
st.caption("Built with ❤️ using Streamlit, LangChain, Ollama, faster-whisper and Piper.")



# The following code is commented out to avoid redundancy. It can be used for reference or future development.


# import streamlit as st
# from langchain_ollama.llms import OllamaLLM
# from langchain_core.prompts import ChatPromptTemplate
# from vector import retrieve

# model = OllamaLLM(model="llama3.2")

# # Prompt template for generating answers
# template = """
# You are an expert AI assistant (Engineer Bot) helping engineers with system designs and component selection.

# Only use the following notes to answer the question. If the question is about you give you proper introduction. 
# If you have any related information, Answer accordingly. If the information is not in the notes, respond with:
# "❌ Sorry, I couldn't find any relevant information in the design notes to answer that question."

# Notes:
# {reviews}

# Question:
# {question}
# """


# prompt = ChatPromptTemplate.from_template(template)
# chain = prompt | model

# st.set_page_config(page_title="EngineerBot", page_icon="⚙️", layout="centered")
# st.title("⚙️ EngineerBot")
# st.markdown("_Ask me about energy systems, configurations, or past design strategies._")

# with st.sidebar:
#     st.header("ℹ️ About")
#     st.markdown("""
#     EngineerBot is powered by local LLMs and project data.
#     Ask about solar systems, turbines, batteries, or configuration strategies.
#     Built with **LangChain**, **Ollama**, and **Streamlit**.
#     """)

# if "messages" not in st.session_state:
#     st.session_state.messages = []

# for msg in st.session_state.messages:
#     with st.chat_message(msg["role"]):
#         st.markdown(msg["content"])

# user_input = st.chat_input("Ask your engineering question...")

# if user_input:
#     st.session_state.messages.append({"role": "user", "content": user_input})
#     with st.chat_message("user"):
#         st.markdown(user_input)

#     retrieved_docs = retrieve.invoke(user_input)

#     if not retrieved_docs:
#         response = "❌ Sorry, I couldn't find any relevant information in the design notes to answer that question."
#     else:
#         formatted_reviews = "\n".join([f"- {doc.page_content}" for doc in retrieved_docs])
#         response = chain.invoke({
#             "reviews": formatted_reviews,
#             "question": user_input
#         })


#     if retrieved_docs:
#         with st.expander("📂 Notes used"):
#             st.markdown(formatted_reviews)


#     response = chain.invoke({
#         "reviews": formatted_reviews,
#         "question": user_input
#     })

#     st.session_state.messages.append({"role": "assistant", "content": response})
#     with st.chat_message("assistant"):
#         st.markdown(f"✅ **EngineerBot:**\n\n{response}")
#         st.json({
#             "question": user_input,
#             "answer": response,
#             "source_notes": [doc.page_content for doc in retrieved_docs]
#         })

# st.markdown("---")
# st.caption("Built with ❤️ using Streamlit, LangChain, and Ollama")




# import streamlit as st
# from langchain.chains import LLMChain
# from langchain.prompts import PromptTemplate
# from langchain_community.llms import Ollama
# from langchain_community.vectorstores import Chroma
# from langchain_ollama import OllamaEmbeddings

# # Load the vector store and embedding model
# embedding_function = OllamaEmbeddings(model="mxbai-embed-large")
# vector_store = Chroma(
#     persist_directory="./engineerbot_db",
#     embedding_function=embedding_function,
#     collection_name="engineering_notes"
# )

# # Prompt template for generating answers
# template = """
# You are an expert AI assistant helping engineers with system designs and component selection.

# Only use the following notes to answer the question. If the information is not in the notes, respond with:
# "❌ Sorry, I couldn't find any relevant information in the design notes to answer that question."

# Notes:
# {reviews}

# Question:
# {question}
# """

# prompt = PromptTemplate.from_template(template)

# llm = Ollama(model="mistral")
# chain = LLMChain(llm=llm, prompt=prompt)

# # Streamlit UI
# st.set_page_config(page_title="EngineerBot", page_icon="🤖")
# st.title("EngineerBot 🛠️")
# st.markdown("Ask your engineering assistant anything related to your design notes.")

# user_input = st.text_input("📝 Ask a question")

# if user_input:
#     # Use similarity_search_with_score to filter by relevance
#     retrieved_docs_with_scores = vector_store.similarity_search_with_score(user_input, k=5)
#     score_threshold = 0.5

#     # Filter only relevant documents
#     filtered_docs = [
#         doc for doc, score in retrieved_docs_with_scores
#         if score < score_threshold
#     ]

#     if not filtered_docs:
#         response = "❌ Sorry, I couldn't find any relevant information in the design notes to answer that question."
#     else:
#         formatted_reviews = "\n".join([f"- {doc.page_content}" for doc in filtered_docs])
#         response = chain.invoke({
#             "reviews": formatted_reviews,
#             "question": user_input
#         })

#         with st.expander("📂 Notes used"):
#             st.markdown(formatted_reviews)

#     # Show the response
#     st.markdown("### 🤖 EngineerBot says:")
#     st.success(response)












# import streamlit as st
# from langchain_ollama.llms import OllamaLLM
# from langchain_core.prompts import ChatPromptTemplate
# from vector import retrieve

# model = OllamaLLM(model="llama3.2")

# template = """
# You are a helpful engineering assistant named Engineer Bot ⚙️.

# Answer technical questions using the following design notes from past engineering projects.
# If the notes don't include enough detail, use common best practices to give a helpful answer.

# Notes:
# {reviews}

# Question:
# {question}
# """

# prompt = ChatPromptTemplate.from_template(template)
# chain = prompt | model

# st.set_page_config(page_title="EngineerBot", page_icon="⚙️", layout="centered")
# st.title("⚙️ EngineerBot")
# st.markdown("_Ask me about energy systems, configurations, or past design strategies._")

# with st.sidebar:
#     st.header("ℹ️ About")
#     st.markdown("""
#     EngineerBot is powered by local LLMs and project data.
#     Ask about solar systems, turbines, batteries, or configuration strategies.
#     Built with **LangChain**, **Ollama**, and **Streamlit**.
#     """)

# if "messages" not in st.session_state:
#     st.session_state.messages = []

# for msg in st.session_state.messages:
#     with st.chat_message(msg["role"]):
#         st.markdown(msg["content"])

# user_input = st.chat_input("Ask your engineering question...")

# if user_input:
#     st.session_state.messages.append({"role": "user", "content": user_input})
#     with st.chat_message("user"):
#         st.markdown(user_input)

#     retrieved_docs = retrieve.invoke(user_input)

#     if not retrieved_docs:
#         response = "❌ Sorry, I couldn't find any relevant information in the design notes to answer that question."
#     else:
#         formatted_reviews = "\n".join([f"- {doc.page_content}" for doc in retrieved_docs])
#         response = chain.invoke({
#             "reviews": formatted_reviews,
#             "question": user_input
#         })


#     if retrieved_docs:
#         with st.expander("📂 Notes used"):
#             st.markdown(formatted_reviews)


#     response = chain.invoke({
#         "reviews": formatted_reviews,
#         "question": user_input
#     })

#     st.session_state.messages.append({"role": "assistant", "content": response})
#     with st.chat_message("assistant"):
#         st.markdown(f"✅ **EngineerBot:**\n\n{response}")
#         st.json({
#             "question": user_input,
#             "answer": response,
#             "source_notes": [doc.page_content for doc in retrieved_docs]
#         })

# st.markdown("---")
# st.caption("Built with ❤️ using Streamlit, LangChain, and Ollama")
