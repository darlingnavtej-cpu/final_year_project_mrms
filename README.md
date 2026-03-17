# PDF Chatbot using Gemini & LangChain

This is a Retrieval-Augmented Generation (RAG) chatbot that allows users to upload PDF documents and ask questions about them using Google's Gemini AI and LangChain.

## Features
- Upload multiple PDFs
- Extracts text and processes it into a vector database
- Intelligent Q&A with memory of the conversation

## Setup & Run
1. Install requirements: `pip install -r req.txt`
2. Add your Gemini API key to `.streamlit/secrets.toml`:
   ```toml
   GOOGLE_API_KEY = "your_api_key_here"
   ```
3. Run the app: `streamlit run app1.py`
