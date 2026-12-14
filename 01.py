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
    """Analyze the user's research topic and divide it into
     exactly three specific and non-overlapping research subtopics.
     """
    prompt=(
       
"""Analyze the user's research topic and divide it into exactly three
clear, specific, and non-overlapping research subtopics.

Each subtopic should cover a different aspect of the main topic.
Make the subtopics suitable for independent web research.

Return only the three subtopics as a numbered list.
Do not provide explanations or additional commentary.

User's research topic:
{user_topic}
"""

    )
    
    response = llm.invoke(prompt)

    return {"final_research_input" : response.content.strip()}




from langgraph.types import interrupt,Command
from langgraph.checkpoint.memory import MemorySaver

def human_reviewer_node(state : State) -> dict:
    """Pause the workflow and present the proposed research subtopics
    to the human for review.

    Wait for the human to either approve the research plan or provide
    feedback for revising it."""

    human_response = interrupt({
        " final_research_input":state["final_research_input"],
        "instruction": (
         "Review the proposed research subtopics. "
         "Type 'approved' to accept the research plan, "
         "or provide feedback to request changes."
        )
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
    """Research the first assigned subtopic using web search.

    Focus on the background, fundamental concepts,
     important facts, and basic understanding of the topic.
     """

    result = search.run(state["final_research_input"][0])
    prompt = ChatPromptTemplate.from_template(
    """
You are an expert web research analyst.

Analyze the web search results for the assigned subtopic.

Your responsibilities:
- Identify the important facts and key information.
- Explain fundamental concepts clearly.
- Include relevant examples wherever available.
- Organize findings into meaningful bullet points.
- Preserve useful source URLs.

Use only the information supported by the search results.
Do not invent facts, statistics, or sources.

Assigned Subtopic:
{subtopic}

Web Search Results:
{news}
"""
)

    chain = prompt|llm|StrOutputParser()

    final_result = chain.invoke({
        "subtopic": state["final_research_input"][0],
        "news":result})
    
    return {"search_results": [final_result]}



def Reasearcher_2_node(state:State)->dict:
    """Research the second assigned subtopic using web search.

Focus on recent developments, important updates,
emerging trends, and real-world applications.
"""
    result = search.run(state["final_research_input"][1])

    prompt = ChatPromptTemplate.from_template(
    """
You are an expert research analyst specializing in
recent developments and industry trends.

Analyze the web search results for the assigned subtopic.

Your responsibilities:
- Identify recent developments and important updates.
- Explain emerging trends and changes.
- Highlight relevant real-world applications.
- Include statistics only when supported by sources.
- Organize findings into clear bullet points.
- Preserve useful source URLs.

Prioritize recent and reliable information.
Do not invent facts, statistics, or sources.
Clearly mention when information is uncertain.

Assigned Subtopic:
{subtopic}

Web Search Results:
{news}
"""
)
    chain = prompt|llm|StrOutputParser()

    final_result = chain.invoke({
        "subtopic": state["final_research_input"][1],
        "news":result})
    
    return {"search_results": [final_result]}

def Reasearcher_3_node(state:State)->dict:
    """Research the third assigned subtopic using web search.

Focus on major challenges, limitations, risks,
different perspectives, and possible solutions.
"""
    result = search.run(state["final_research_input"][2])
    
    prompt = ChatPromptTemplate.from_template(
    """
You are an expert research analyst.

Analyze the web search results for the assigned subtopic.

Your responsibilities:
- Identify major challenges and limitations.
- Explain potential risks and problems.
- Present different perspectives and counterarguments.
- Identify possible solutions and future considerations.
- Organize findings into clear bullet points.
- Preserve useful source URLs.

Support important claims with available evidence.
Do not invent facts, statistics, or sources.

Assigned Subtopic:
{subtopic}

Web Search Results:
{news}
"""
)
    chain = prompt|llm|StrOutputParser()

    final_result = chain.invoke({
        "subtopic": state["final_research_input"][2],
        "news":result})
    
    return {"search_results": [final_result]}


def combine_research_node(state:State)->dict:
    """Combine the research findings collected from all three
researcher nodes into one consolidated research analysis.

Remove duplicate information, organize related findings,
and preserve important facts and source references.
"""    
    prompt = ChatPromptTemplate.from_template(
    """
You are an expert research analyst.

Your task is to combine the findings from all three
independent research agents into one comprehensive
research analysis.

Follow these instructions:

1. Combine related information from all researchers.
2. Remove duplicate and repetitive information.
3. Organize findings under meaningful headings.
4. Identify important facts, trends, and insights.
5. Highlight conflicting information wherever found.
6. Preserve relevant statistics and source URLs.
7. Maintain factual accuracy and logical flow.

Do not introduce unsupported information.
Do not invent facts or references.

Return a well-organized and readable research analysis.

Research Findings:
{result}
"""
)
    chain = prompt|llm|StrOutputParser()
    result = chain.invoke({"result":state["research_result"]})

    return {"research_analyst":result.content.strip()}



def human_reviewer_2_node(state : State) -> dict:
    """Pause the workflow and present the combined research
analysis to the human for review.

Wait for the human to approve the analysis
or provide feedback before generating the final report.
"""
    human_response = interrupt({
        "research_analyst":State["research_analyst"],
        "instruction": (
           "Review the combined research analysis carefully. "
           "Type 'approved' to accept it, "
            "or provide feedback if any changes are required."
         )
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
    """Generate a professional and well-structured final
research report using the human-approved research analysis.
"""
    prompt = ChatPromptTemplate.from_template(
    """
You are a professional research report writer.

Convert the provided approved research analysis into
a comprehensive, professional, and well-structured
research report.

Organize the report using these sections:

1. Research Title
2. Executive Summary
3. Introduction
4. Key Findings
5. Detailed Analysis
6. Challenges and Limitations
7. Conclusion
8. References and Sources

Instructions:
- Use clear headings and subheadings.
- Present important findings in bullet points.
- Maintain a logical flow throughout the report.
- Use professional and easy-to-understand language.
- Preserve important facts and statistics.
- Preserve the available source URLs.
- Do not invent facts or references.
- Do not add information that is not present
  in the approved research analysis.

Approved Research Analysis:
{result}
"""
)
    chain = prompt|llm|StrOutputParser()
    result = chain.invoke({"result":state["research_analyst"]})
    return {"final_report":result}


from langgraph.graph import StateGraph , END , START
# create the graph
graph = StateGraph(State)

# add the nodes to your graph
graph.add_node("research_topic",research_topic_node)
graph.add_node("human_reviewer",human_reviewer_node)
graph.add_node("Reasearcher_1",Reasearcher_1_node)
graph.add_node("Reasearcher_2",Reasearcher_2_node)
graph.add_node("Reasearcher_3",Reasearcher_3_node)
graph.add_node("combine_research",combine_research_node)
graph.add_node("human_reviewer_2",human_reviewer_2_node)
graph.add_node("final_result",final_result_node)


# # add the edges
# graph.add_edge(START,"research_topic")
# graph.add_conditional_edges(
#     "research_topic"
# )


# graph.add_conditional_edges(
#     "classifier",route_query
# )








# from langgraph.graph import StateGraph , START , END 

# #create the graph
# graph = StateGraph(pipelinestate)

# #add the nodes in our graph 

# graph.add_node("editor",editor_node)
# graph.add_node("scriptwriter",scriptwriter_node)
# graph.add_node("translator",translator_node)