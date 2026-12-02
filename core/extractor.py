#Actionable items, decisions, questions


from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

import os

def get_llm():
    return ChatMistralAI(model = "mistral-small-latest", mistral_api_key = os.getenv("MISTRAL_API_KEY"))


def build_chain(prompt : str) :
    llm = get_llm()

    return (
        RunnablePassthrough() | RunnableLambda(lambda x : {"text" : x}) | ChatPromptTemplate.from_messages(
            [
                ("system" , prompt),
                ("human", "{text}"),
            ]) | llm | StrOutputParser()
        )
    
def get_actionable_items(transcript : str):
    prompt = """you are a expert meeting analyst. from the meeting transcript, identify the actionable items:
            Task decription\n
            Task owner\n
            owner (who is responsible)\n
            deadline(if mentioned else write not specified) \n
            "format as a numbered list. if none found say 'No action items found"""

    chain = build_chain(prompt)

    return chain.invoke(transcript)

def get_decisions(transcript : str):
    prompt = """you are an expert meeting analyst. from the meeting transcript,
            extract all key decisions made. format as a numbered list.
            if none found say 'No key decisions found"""

    chain = build_chain(prompt)
    return chain.invoke(transcript)

def extract_questions(transcript : str):

    prompt = """from the meeting transcript, extract all the unresolved questions that were raised. format as a numbered list
            or topics needing follow-up, format as a numbered list.     
            if none found say 'No open questions found"""

    chain = build_chain(prompt)
    return chain.invoke(transcript)




