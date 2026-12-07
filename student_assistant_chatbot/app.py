# ==========================
# UAEU CS Student Assistant Chatbot - Streamlit Version
# ==========================

import os
import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings

# -----------------------------
# Page setup
st.set_page_config(page_title="UAEU CS Student Assistant", page_icon="🎓")
st.title("🎓 UAEU CS Student Assistant Chatbot")
st.write("Ask me about any Computer Science course offered at UAEU.")

# -----------------------------
# Load course file
course_file = "uaeu_cs_courses.txt"

if not os.path.exists(course_file):
    st.error(f"File {course_file} not found in the folder!")
    st.stop()

loader = TextLoader(course_file)
documents = loader.load()

# -----------------------------
# Split text
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(documents)

# -----------------------------
# Embeddings & Vector Database
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

if os.path.exists("chroma_db"):
    st.info("✅ Loading existing Chroma database...")
    vectorstore = Chroma(embedding_function=embeddings, persist_directory="chroma_db")
else:
    st.info("🧠 Creating new Chroma vector database...")
    vectorstore = Chroma.from_documents(texts, embeddings, persist_directory="chroma_db")

# -----------------------------
# Initialize Ollama LLM
llm = Ollama(model="phi3.5")  # or "llama3"

# -----------------------------
# System prompt
system_prompt = """
You are a helpful AI assistant specialized in the Computer Science Department of UAEU.
Use only the document context or prior conversation to answer questions.
If the answer is unknown, say: "I’m not sure, that information isn’t in the course database."

Previous conversation:
{history}

Document context:
{context}
"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

# -----------------------------
# Session state for chat history
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# User input
user_input = st.text_input("Type your question here:")

if user_input:
    retriever = vectorstore.as_retriever()

    # Save user question
    st.session_state.history.append({"role": "user", "content": user_input})

    # Retrieve documents
    relevant_docs = retriever.invoke(user_input)
    context_documents_str = "\n\n".join(doc.page_content for doc in relevant_docs)

    # Prepare LLM chain
    qa_prompt_local = qa_prompt.partial(history=st.session_state.history, context=context_documents_str)
    llm_chain = {"input": RunnablePassthrough()} | qa_prompt_local | llm

    # Get response
    result = llm_chain.invoke(user_input)

    # Save assistant response
    st.session_state.history.append({"role": "assistant", "content": result})

# -----------------------------
# Display conversation
for chat in st.session_state.history:
    if chat["role"] == "user":
        st.markdown(f"**🧑‍🎓 You:** {chat['content']}")
    else:
        st.markdown(f"**🤖 Bot:** {chat['content']}")
