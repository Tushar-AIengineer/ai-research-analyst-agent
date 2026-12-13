from dotenv import load_dotenv
load_dotenv()
from rich import print
import operator

from typing import TypedDict,Annotated

# -------create state----------
class State(TypedDict):
    user_topic : str
    final_research_input :list[str]

    human_approval : bool
    review_feedback : str

    search_results: Annotated[list, operator.add]

    research_analyst : str

    human_approval_2 : bool
    review_feedback_2  : str

    final_report : str 

from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-3.7-flash")


# -----------nodes---------------


def research_topic_node (state : State) -> dict:
    """extract the topic and give us some seacherch topic that i can further research"""

    prompt=(
        "you work is finalise the research topic because the user give a topic only"
        "you can research buy using llm and give the final research topic"
        "and the topic is"
        f"text:\n{state["user_input"]}"
    )
    
    response = llm.invoke(prompt)

    return {"final_research_input" : response.content.strip()}




from langgraph.types import interrupt,Command
from langgraph.checkpoint.memory import MemorySaver

def human_reviewer_node(state : State) -> dict:
    "pause the graph and wait for human to approve or give feedback"
    human_response = interrupt({
        " final_research_input":state["final_research_input"],
        "instruction": "Type 'approved' to accept, or type your feedback to request a rewrite."
    })

    response = human_response.strip()

     
    if response.lower() in ["approved", "approve", "yes", "ok", "good"]:
        return {
            "human_approval": True,
            "review_feedback": "Approved by human."
        }
    else:
        return {
            "human_approval": False,
            "review_feedback": response
        }




from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_tavily import TavilySearch   # ya use nahi kiya ha is teacher na 
search = TavilySearch()

def Reasearcher_1_node(state:State)->dict:
    "you can research the topic given in final_research_topic"

    result = search.run(state["final_research_input"])

    prompt = ChatPromptTemplate.from_template(
   """you are a helpful ai assistant give and simplify the news into clear bullet point {news}"""
    )
    chain = prompt|llm|StrOutputParser()

    final_result = chain.invoke({"news":result})
    
    return {"research_results":final_result.content.strip()}



def Reasearcher_2_node(state:State)->dict:
    "you can research the topic given in final_research_topic"

    result = search.run(state["final_research_input"])

    prompt = ChatPromptTemplate.from_template(
   """you are a helpful ai assistant give and simplify the news into clear bullet point {news}"""
    )
    chain = prompt|llm|StrOutputParser()

    final_result = chain.invoke({"news":result})
    
    return {"research_results":final_result.content.strip()}


def Reasearcher_3_node(state:State)->dict:
    "you can research the topic given in final_research_topic"

    result = search.run(state["final_research_input"])
    
    prompt = ChatPromptTemplate.from_template(
   """you are a helpful ai assistant give and simplify the news into clear bullet point {news}"""
    )
    chain = prompt|llm|StrOutputParser()

    final_result = chain.invoke({"news":result})
    
    return {"research_results":final_result.content.strip()}



def combine_research_node(state:State)->dict:
    "you are a research combine node"
    prompt = ChatPromptTemplate.from_template(
        "you can combine the all three result and delet the same and summerize and give a look beautiful output  the raw result is{result}"
    )
    chain = prompt|llm|StrOutputParser()
    result = chain.invoke({"result":state["research_result"]})

    return {"research_analyst":result.content.strip()}



def human_reviewer_node(state : State) -> dict:
    "pause the graph and wait for human to approve or give feedback"
    human_response = interrupt({
        "research_analyst":State["research_analyst"],
        "instruction": "Type 'approved' to accept, or type your feedback to request a rewrite."
      })

    response = human_response.strip()

     
    if response.lower() in ["approved", "approve", "yes", "ok", "good"]:
        return {
            "human_approval_2": True,
            "review_feedback_2": "Approved by human."
        }
    else:
        return {
            "human_approval_2": False,
            "review_feedback_2": response
        }

def final_result_node(state:State)->dict:
    "you are present to give the final ouptup"
    prompt = ChatPromptTemplate.from_template(
        """give me a good output for the research not add extra things to your side only mangage the info of this {result}"""
    )
    chain = prompt|llm|StrOutputParser()
    result = chain.invoke({"result":state["research_analyst"]})
    return {"final_report":result}

