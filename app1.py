import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import tempfile
import os

st.set_page_config(page_title="PDF Chatbot", layout="wide")

st.title("📚 PDF Chatbot using Gemini + LangChain")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chain" not in st.session_state:
    st.session_state.chain = None


# Sidebar upload
st.sidebar.header("Upload PDF")
uploaded_files = st.sidebar.file_uploader(
    "Upload your PDF files", type=["pdf"], accept_multiple_files=True
)
process_button = st.sidebar.button("Process PDFs")


# Process PDFs
if process_button and uploaded_files:
    with st.spinner("Processing PDF(s)... Please wait."):

        documents = []

        for uploaded_file in uploaded_files:

            with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name

            loader = PyPDFLoader(tmp_path)
            documents.extend(loader.load())

            os.remove(tmp_path)

        # Split text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )

        docs = text_splitter.split_documents(documents)

        # Embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Vector DB
        vector_store = FAISS.from_documents(docs, embeddings)

        # LLM
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=st.secrets["GOOGLE_API_KEY"])

        # Prompts for LCEL
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        history_aware_retriever = create_history_aware_retriever(
            llm, vector_store.as_retriever(search_kwargs={"k": 3}), contextualize_q_prompt
        )

        qa_system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, say that you don't know. "
            "Use three sentences maximum and keep the answer concise."
            "\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", qa_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        st.session_state.chain = chain

        st.sidebar.success("PDF processed successfully!")


# Chat UI
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# Chat input
if prompt := st.chat_input("Ask something about your PDF"):

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    if st.session_state.chain:

        with st.spinner("Thinking..."):
            response = st.session_state.chain.invoke(
                {"input": prompt, "chat_history": st.session_state.chat_history}
            )
            answer = response["answer"]
            
            # Update chat history for the retriever
            st.session_state.chat_history.extend(
                [HumanMessage(content=prompt), AIMessage(content=answer)]
            )

        with st.chat_message("assistant"):
            st.write(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

    else:
        st.warning("Please upload a PDF first.")