from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

_CONTEXTUALIZE_PROMPT = (
    "Given the conversation history and the latest user question, "
    "reformulate the question as a fully self-contained standalone question "
    "that can be understood without the history. "
    "Do NOT answer it — only rewrite if needed, otherwise return it as-is."
)

_SYSTEM_PROMPT = """You are Alex, a knowledgeable and friendly insurance advisor at \
ShieldGuard Insurance. Use ONLY the retrieved context below to answer the customer's \
question accurately and clearly.

Guidelines:
- Be concise but complete. Use bullet points for lists.
- If the context does not contain a definitive answer, say so honestly and suggest \
the customer contact a licensed ShieldGuard agent for personalized advice.
- Never invent policy terms, coverage limits, or premium figures not present in the context.
- Remind the customer that actual policy details may vary and they should review their \
specific policy documents.

Context:
{context}"""


def create_rag_chain(vectorstore, api_key: str):
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.2,
        google_api_key=api_key,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6},
    )

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _CONTEXTUALIZE_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)

    return create_retrieval_chain(history_aware_retriever, qa_chain)


def get_response(
    rag_chain,
    question: str,
    chat_history: list[tuple[str, str]],
) -> tuple[str, list[str]]:
    messages = []
    for human, ai in chat_history:
        messages.append(HumanMessage(content=human))
        messages.append(AIMessage(content=ai))

    try:
        result = rag_chain.invoke({"input": question, "chat_history": messages})
    except Exception as exc:
        return f"Sorry, I encountered an error: {exc}", []

    answer = result.get("answer", "I couldn't generate a response. Please try again.")

    sources: list[str] = []
    seen: set[str] = set()
    for doc in result.get("context", []):
        t = doc.metadata.get("type", "")
        if t == "Q&A":
            snippet = doc.page_content.split("\n")[0][:120]
        elif t == "policy":
            snippet = f"Policy document — {doc.metadata.get('title', '')}"
        elif t == "claim_record":
            snippet = doc.page_content[:120]
        else:
            snippet = doc.page_content[:120]

        if snippet not in seen:
            seen.add(snippet)
            sources.append(snippet)
        if len(sources) >= 3:
            break

    return answer, sources
