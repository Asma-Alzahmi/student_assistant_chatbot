# UAEU CS Student Assistant Chatbot

A retrieval-augmented Streamlit chatbot that answers UAEU Computer Science course questions using the supplied course catalog and a locally hosted Ollama model.

## Technologies

- Python 3.11+
- Streamlit
- LangChain
- ChromaDB
- Sentence Transformers embeddings
- Ollama

![Demo](./demo.png)

## Install and run locally

1. Open the project directory: `cd student_assistant_chatbot`.
2. Create and activate a virtual environment: `py -3.11 -m venv venv` then `venv\Scripts\Activate.ps1`.
3. Install the required packages from your dependency specification, or install the LangChain, ChromaDB, Streamlit, and sentence-transformers packages used by `student_assistant_chatbot/app.py`.
4. Install and start Ollama, then pull the model used by the app: `ollama pull phi3.5`.
5. From `student_assistant_chatbot/`, run `streamlit run app.py`.
6. Open the local URL shown by Streamlit, usually `http://localhost:8501`.

The local `chroma_db/` index is generated data and is excluded from version control.
