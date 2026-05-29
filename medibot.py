import os
import streamlit as st
from dotenv import load_dotenv
from datetime import datetime
import uuid
import time

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="Medibot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

DB_FAISS_PATH = "vectorstore/db_faiss"

TEMPERATURE = 0.5
K_VALUE = 4
TYPING_SPEED = 0.003


# ---------------- CSS ---------------- #
st.markdown("""
<style>
.stApp{
background:white !important;
color:black;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DEFAULT VECTORSTORE ---------------- #
@st.cache_resource
def get_vectorstore():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return db


# ---------------- VECTORSTORE FROM UPLOADED FILE ---------------- #
@st.cache_resource
def create_vectorstore_from_upload(file):

    temp_path = f"temp_{file.name}"

    with open(temp_path, "wb") as f:
        f.write(file.getbuffer())

    loader = PyPDFLoader(temp_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    texts = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(texts, embeddings)

    os.remove(temp_path)

    return db


# ---------------- LLM ---------------- #
@st.cache_resource
def load_llm():

    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=TEMPERATURE,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

    return llm


# ---------------- PROMPT ---------------- #
def custom_prompt():

    template = """
You are a professional AI medical assistant.

Rules:
• Answer only from the provided context
• If answer not available say politely
• Explain clearly using bullet points
• Be concise and accurate

Context:
{context}

Question:
{question}

Professional Answer:
"""

    return PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )


# ---------------- QA CHAIN ---------------- #
@st.cache_resource
def load_qa_chain(uploaded_file=None):

    if uploaded_file is not None:
        vectorstore = create_vectorstore_from_upload(uploaded_file)
    else:
        vectorstore = get_vectorstore()

    llm = load_llm()

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": K_VALUE,
                "lambda_mult": 0.5
            }
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": custom_prompt()}
    )

    return qa_chain


# ---------------- TYPING EFFECT ---------------- #
def typing_effect(text):

    placeholder = st.empty()
    displayed = ""

    for char in text:
        displayed += char
        placeholder.markdown(displayed + "▌")
        time.sleep(TYPING_SPEED)

    placeholder.markdown(displayed)
    return displayed


# ---------------- CHAT TITLE ---------------- #
def generate_chat_title(messages):

    for m in messages:
        if m["role"] == "user":
            return m["content"][:30]

    return "New Chat"


# ---------------- SESSION STATE ---------------- #
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = {}

if "chat_titles" not in st.session_state:
    st.session_state.chat_titles = {}

if "current_chat" not in st.session_state:

    cid = str(uuid.uuid4())

    st.session_state.current_chat = cid
    st.session_state.chat_sessions[cid] = []
    st.session_state.chat_titles[cid] = "New Chat"


messages = st.session_state.chat_sessions[st.session_state.current_chat]


# ---------------- SIDEBAR ---------------- #
with st.sidebar:

    st.markdown("## 🩺 Medibot")

    # NEW CHAT
    if st.button("➕ New Chat", use_container_width=True):

        cid = str(uuid.uuid4())

        st.session_state.chat_sessions[cid] = []
        st.session_state.chat_titles[cid] = "New Chat"
        st.session_state.current_chat = cid

        st.rerun()

    st.markdown("---")

    # FILE UPLOAD
    st.markdown("### 📂 Upload Medical Document")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file:
        st.success("Answers will be based on uploaded document")
    else:
        st.info("Using default medical knowledge base")

    st.markdown("---")

    # CHAT LIST
    st.markdown("### 💬 Chats")

    for cid in st.session_state.chat_sessions:

        title = st.session_state.chat_titles[cid]

        if st.button(title, key=cid, use_container_width=True):

            st.session_state.current_chat = cid
            st.rerun()

    st.markdown("---")

    # CLEAR CHATS
    if st.button("🧹 Clear All Chats", use_container_width=True):

        st.session_state.chat_sessions = {}
        st.session_state.chat_titles = {}

        cid = str(uuid.uuid4())

        st.session_state.chat_sessions[cid] = []
        st.session_state.chat_titles[cid] = "New Chat"
        st.session_state.current_chat = cid

        st.rerun()


# ---------------- DISPLAY CHAT ---------------- #
for msg in messages:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# ---------------- USER INPUT ---------------- #
prompt = st.chat_input("Ask medical question...")

st.warning("⚠️ This AI provides general medical information only. Consult a doctor for medical advice.")

if prompt:

    time_now = datetime.now().strftime("%H:%M")

    # USER MESSAGE
    with st.chat_message("user"):
        st.write(prompt)

    messages.append({
        "role": "user",
        "content": prompt,
        "time": time_now
    })

    if len(messages) == 1:
        st.session_state.chat_titles[
            st.session_state.current_chat
        ] = generate_chat_title(messages)

    # ASSISTANT RESPONSE
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            qa_chain = load_qa_chain(uploaded_file)

            response = qa_chain.invoke({
                "query": prompt
            })

            answer = response["result"]
            sources = response["source_documents"]

        result = typing_effect(answer)

    messages.append({
        "role": "assistant",
        "content": result,
        "time": time_now
    })
    import streamlit as st

# ================= SESSION STATE =================
if "show_form" not in st.session_state:
    st.session_state.show_form = False

if "user_profile" not in st.session_state:
    st.session_state.user_profile = {}

# ================= FLOATING BUTTON CSS =================
st.markdown("""
<style>
.floating-btn {
    position: fixed;
    bottom: 30px;
    right: 30px;
    background-color: #4CAF50;
    color: white;
    border-radius: 50%;
    width: 60px;
    height: 60px;
    font-size: 30px;
    text-align: center;
    line-height: 60px;
    cursor: pointer;
    box-shadow: 2px 2px 10px rgba(0,0,0,0.3);
}
</style>
""", unsafe_allow_html=True)