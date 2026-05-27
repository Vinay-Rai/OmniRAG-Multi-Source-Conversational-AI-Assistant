# Multi-Source RAG Chatbot (PDF + DOCX + TXT + CSV + Website + API + YouTube)

import streamlit as st
import os
import time
import tempfile
import requests

from dotenv import load_dotenv

# =========================================
# LLM
# =========================================

from langchain_groq import ChatGroq

# =========================================
# Embeddings
# =========================================

from langchain_huggingface import HuggingFaceEmbeddings

# =========================================
# Prompt + Output
# =========================================

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# =========================================
# LCEL
# =========================================

from langchain_core.runnables import RunnablePassthrough

# =========================================
# Chat History
# =========================================

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# =========================================
# Documents
# =========================================

from langchain_core.documents import Document

# =========================================
# Text Splitter
# =========================================

from langchain_text_splitters import RecursiveCharacterTextSplitter

# =========================================
# Vector Store
# =========================================

from langchain_community.vectorstores import FAISS

# =========================================
# Loaders
# =========================================

from youtube_transcript_api import (
    YouTubeTranscriptApi
)

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    WebBaseLoader,
    YoutubeLoader
)


# =========================================
# Load Environment Variables
# =========================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


# =========================================
# Streamlit Config
# =========================================

st.set_page_config(
    page_title="Multi Source RAG Chatbot",
    layout="wide"
)

st.title("Multi Source RAG Chatbot")


# =========================================
# LLM
# =========================================

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile"
)


# =========================================
# Prompt
# =========================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
Answer the question ONLY from the provided context.

<context>
{context}
</context>
"""
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{question}")
    ]
)


# =========================================
# Format Documents
# =========================================


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# =========================================
# Chat History Store
# =========================================

if "store" not in st.session_state:
    st.session_state.store = {}



def get_session_history(session_id):

    if session_id not in st.session_state.store:

        st.session_state.store[session_id] = (
            InMemoryChatMessageHistory()
        )

    return st.session_state.store[session_id]


# =========================================
# Sidebar
# =========================================

with st.sidebar:

    st.header("Upload Data Sources")

    # =====================================
    # File Upload
    # =====================================

    uploaded_files = st.file_uploader(
        "Upload Files",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True
    )

    # =====================================
    # Website URLs
    # =====================================

    website_urls = st.text_area(
        "Website URLs (One Per Line)"
    )

    # =====================================
    # API URL
    # =====================================

    api_url = st.text_input(
        "API URL"
    )

    # =====================================
    # YouTube URLs
    # =====================================

    youtube_urls = st.text_area(
        "YouTube URLs (One Per Line)"
    )

    # =====================================
    # Process Button
    # =====================================

    process_button = st.button(
        "Create Knowledge Base"
    )


# =========================================
# Create Knowledge Base
# =========================================

if process_button:

    with st.spinner("Processing Data Sources..."):

        all_docs = []

        # =====================================
        # Process Uploaded Files
        # =====================================

        if uploaded_files:

            for uploaded_file in uploaded_files:

                # Save temporary file
                suffix = os.path.splitext(
                    uploaded_file.name
                )[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as tmp_file:

                    tmp_file.write(uploaded_file.read())

                    temp_file_path = tmp_file.name

                # =================================
                # PDF
                # =================================

                if suffix == ".pdf":

                    loader = PyPDFLoader(temp_file_path)

                # =================================
                # DOCX
                # =================================

                elif suffix == ".docx":

                    loader = Docx2txtLoader(temp_file_path)

                # =================================
                # TXT
                # =================================

                elif suffix == ".txt":

                    loader = TextLoader(temp_file_path)

                # =================================
                # CSV
                # =================================

                elif suffix == ".csv":

                    loader = CSVLoader(temp_file_path)

                else:
                    continue

                docs = loader.load()

                # Add metadata
                for doc in docs:

                    doc.metadata["source"] = uploaded_file.name

                    doc.metadata["type"] = suffix

                all_docs.extend(docs)

        # =====================================
        # Process Websites
        # =====================================

        if website_urls:

            url_list = website_urls.splitlines()

            for url in url_list:

                if url.strip():

                    loader = WebBaseLoader(url)

                    docs = loader.load()

                    for doc in docs:

                        doc.metadata["source"] = url

                        doc.metadata["type"] = "website"

                    all_docs.extend(docs)

        # =====================================
        # Process API
        # =====================================

        if api_url:

            response = requests.get(api_url)

            data = response.json()

            api_docs = []

            if isinstance(data, list):

                for item in data:

                    content = "\n".join(
                        [f"{key}: {value}" for key, value in item.items()]
                    )

                    api_docs.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": api_url,
                                "type": "api"
                            }
                        )
                    )

            elif isinstance(data, dict):

                content = "\n".join(
                    [f"{key}: {value}" for key, value in data.items()]
                )

                api_docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": api_url,
                            "type": "api"
                        }
                    )
                )

            all_docs.extend(api_docs)

        # =====================================
        # Process YouTube
        # =====================================

        if youtube_urls:

            youtube_list = youtube_urls.splitlines()

            for yt_url in youtube_list:

                if yt_url.strip():

                    try:

                        # Extract Video ID
                        if "v=" in yt_url:

                            video_id = yt_url.split("v=")[1].split("&")[0]

                        elif "youtu.be/" in yt_url:

                            video_id = yt_url.split("youtu.be/")[1]

                        else:

                            st.warning(
                                f"Invalid YouTube URL: {yt_url}"
                            )

                            continue

                        # Create API Instance
                        ytt_api = YouTubeTranscriptApi()

                        # Fetch Transcript
                        transcript = ytt_api.fetch(video_id,languages=["en", "hi", "auto"])

                        # Convert transcript to text
                        transcript_text = " ".join(
                            [
                                item.text
                                for item in transcript
                            ]
                        )

                        # Create Document
                        doc = Document(
                            page_content=transcript_text,
                            metadata={
                                "source": yt_url,
                                "type": "youtube"
                            }
                        )

                        all_docs.append(doc)

                    except Exception as e:

                        st.warning(
                            f"Could not process YouTube video: {yt_url}"
                        )

                        st.error(str(e))

        # =====================================
        # Split Documents
        # =====================================

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        final_documents = text_splitter.split_documents(
            all_docs


        )

        # =====================================
        # Check Empty Documents
        # =====================================

        if not final_documents:

            st.error(
                "No documents were loaded from the provided sources."
            )

            st.stop()

        # =====================================
        # Embeddings
        # =====================================

        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5"
        )

        # =====================================
        # Vector Store
        # =====================================

        vectors = FAISS.from_documents(
            final_documents,
            embeddings
        )

        st.session_state.vectors = vectors

        st.success("Knowledge Base Created Successfully!")


# =========================================
# Display Chat History
# =========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =========================================
# Chat Input
# =========================================

user_question = st.chat_input(
    "Ask a question"
)


# =========================================
# RAG Chatbot
# =========================================

if user_question:

    if "vectors" not in st.session_state:

        st.warning(
            "Please create knowledge base first"
        )

        st.stop()

    # =====================================
    # Show User Message
    # =====================================

    with st.chat_message("user"):
        st.markdown(user_question)

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    # =====================================
    # Retriever
    # =====================================

    retriever = st.session_state.vectors.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4}
    )

    # =====================================
    # RAG Chain
    # =====================================

    rag_chain = (
        {
            "context": lambda x: format_docs(
                retriever.invoke(x["question"])
            ),
            "question": lambda x: x["question"],
            "chat_history": lambda x: x["chat_history"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # =====================================
    # Conversational Chain
    # =====================================

    conversational_rag_chain = (
        RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="question",
            history_messages_key="chat_history",
        )
    )

    # =====================================
    # Generate Response
    # =====================================

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            start = time.process_time()

            response = conversational_rag_chain.invoke(
                {"question": user_question},
                config={
                    "configurable": {
                        "session_id": "user_1"
                    }
                }
            )

            st.markdown(response)

            st.caption(
                f"Response Time: {time.process_time() - start:.2f} sec"
            )

    # =====================================
    # Save AI Response
    # =====================================

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )

    # =====================================
    # Similarity Search Viewer
    # =====================================

    with st.expander("Retrieved Chunks"):

        docs = retriever.invoke(user_question)

        for i, doc in enumerate(docs):

            st.write(f"### Result {i+1}")

            st.write(
                f"Source: {doc.metadata.get('source')}"
            )

            st.write(
                f"Type: {doc.metadata.get('type')}"
            )

            st.write(doc.page_content)

            st.write("--------------------------------")
