import os
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever


def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3,
    )

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def _make_chain(vector_store):
    retriever = get_retriever(vector_store, k=4)
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an expert meeting assistant. Answer the question using only "
         "the context below. If the answer is not in the context, say: "
         "\"I could not find this information in the meeting transcript.\" "
         "Be concise and precise. If quoting someone, say so clearly.\n\n"
         "Context from the meeting transcript:\n{context}"),
        ("human", "{question}"),
    ])

    return (
        {"context": retriever | RunnableLambda(format_docs),
         "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )


def build_rag_chain(transcript: str):
    return _make_chain(build_vector_store(transcript))


def load_rag_chain():
    return _make_chain(load_vector_store())


def ask_questions(rag_chain, question: str) -> str:
    print(f"Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer