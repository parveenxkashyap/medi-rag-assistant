import os

from dotenv import load_dotenv


CHITCHAT = {
    "hi": "Hello. How can I help you?",
    "hello": "Hello. How may I assist you?",
    "hey": "Hello. What can I do for you?",
    "bye": "Goodbye. Take care.",
    "thanks": "You are welcome.",
}

DEFAULT_INDEX_NAME = "reschatbot"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"


def extract_text(content) -> str:
    """Extract clean text from string or structured Gemini response content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                texts.append(str(part["text"]))
            else:
                texts.append(str(part))
        return " ".join(texts).strip()
    return str(content)


def build_prompt(context: str, user_query: str) -> str:
    """Build a grounded RAG prompt for the medical assistant."""
    return (
        "You are a helpful medical assistant. Use the following medical report "
        "information to answer the user's question.\n\n"
        f"Medical Report Data:\n{context}\n\n"
        f"User Question: {user_query}\n\n"
        "Instructions:\n"
        "- Answer based ONLY on the provided medical data\n"
        "- If information is not available, say so clearly\n"
        "- Be concise and accurate\n"
        "- Use medical terminology appropriately\n\n"
        "Answer:\n"
    )


def answer_question(user_query: str, vector_store, llm, k: int = 3) -> str:
    """Answer a single user query using chitchat or RAG retrieval + LLM."""
    cleaned = user_query.strip()
    if not cleaned:
        return ""

    lowered = cleaned.lower()
    if lowered in CHITCHAT:
        return CHITCHAT[lowered]

    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    relevant_docs = retriever.invoke(cleaned)
    if not relevant_docs:
        return "I could not find relevant information in the medical report."

    context = "\n\n".join(doc.page_content for doc in relevant_docs)
    prompt = build_prompt(context, cleaned)
    response = llm.invoke(prompt)
    return extract_text(getattr(response, "content", response))


def create_clients():
    """Validate API keys and initialize Pinecone vector store and Gemini LLM."""
    load_dotenv()

    pinecone_api_key = (os.getenv("PINECONE_API_KEY") or "").strip()
    gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip()

    if not pinecone_api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is not configured. Set it in your environment or .env file."
        )
    if not gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set it in your environment or .env file."
        )

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_pinecone import PineconeVectorStore
    from pinecone import Pinecone

    Pinecone(api_key=pinecone_api_key)

    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    print("Connecting to Pinecone cloud database...")
    vector_store = PineconeVectorStore(
        index_name=os.getenv("PINECONE_INDEX", DEFAULT_INDEX_NAME),
        embedding=embeddings,
    )
    print("Connected to Pinecone successfully!")

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        temperature=0.3,
        google_api_key=gemini_api_key,
    )
    return vector_store, llm


def main() -> None:
    vector_store, llm = create_clients()

    print("\nMedical Chatbot (Pinecone Version)")
    print("=" * 50)
    print("Ask questions about the medical report.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            user_query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if not user_query:
            continue

        if user_query.lower() in {"quit", "exit"}:
            print("Bot: Goodbye!")
            break

        try:
            answer = answer_question(user_query, vector_store, llm)
            print(f"Bot: {answer}\n")
        except Exception as exc:
            print(f"Bot: Sorry, an error occurred while answering your question: {exc}\n")


if __name__ == "__main__":
    main()
