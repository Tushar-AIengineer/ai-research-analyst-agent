# -------------- AI RESEARCH ANALYST AGENT ------------------ #

# ---------------- IMPORT LIBRARY ----------------

# ---------------- FOR LOAD THE ENVIRONMENT VARIABLES --------------
from dotenv import load_dotenv
load_dotenv()
import operator
# --------------- FOR CREATE STATE --------------------
from typing import TypedDict,Annotated

# --------------- FOR USE GEMINI MODEL (USE LANGCHAIN)---------------
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(
    model="gemini-3.7-flash",
    max_output_tokens=8192
)

# --------------FOR HUMAN REVIEWER NODE--------------------
from langgraph.types import interrupt,Command
from langgraph.checkpoint.memory import MemorySaver

# ---------------FOR RESEARCHER NODE(USE LANGCHAIN )----------------
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

#--------------FOR LIVE SEARCHING ON INTERNET-----------------
from langchain_tavily import TavilySearch   
search = TavilySearch()

#-------------FOR ADD NODES AND EDGES IN GRAPH AND COMPILE IT-------------------
from langgraph.graph import StateGraph , END , START



# ------------------CREATE STATE-----------------------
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



# ----------------CREATE NODES----------------------


#----------------1ST NODE -> FOR GIVE FINAL RESEARCH TOPIC-------------
def research_topic_node (state : State) -> dict:
    prompt = f"""
       Analyze the user's research topic and divide it into exactly three
       clear, specific, and non-overlapping research subtopics.

       Each subtopic should cover a different aspect of the main topic.
       Make the subtopics suitable for independent web research.

       If human feedback is provided, revise the research subtopics
       according to that feedback.

       Return only the three subtopics as a numbered list.
       Do not provide explanations or additional commentary.

       User's research topic:
       {state["user_topic"]}

       Human feedback:
       {state.get("review_feedback", "No feedback provided.")}
    """

    response = llm.invoke(prompt)
    content = response.content[0]["text"]

    subtopics = [
    line.strip().lstrip("0123456789.-) ")
    for line in content.strip().splitlines()
    if line.strip()
    ]

# -----------------VALIDATE THE NO OF SUBTOPIC-------------------
    if len(subtopics) != 3:
       raise ValueError("Research planner must return exactly 3 subtopics.")


    return {"final_research_input": subtopics}


#------------2ND NODE -> FOR APPROVE THE TOPIC BY HUMAN--------------
def human_reviewer_node(state : State) -> dict:
    """Pause the workflow and present the proposed research subtopics
    to the human for review.

    Wait for the human to either approve the research plan or provide
    feedback for revising it."""

    human_response = interrupt({
        "final_research_input":state["final_research_input"],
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

#-----------3RD NODE -> FOR RESEARCH THE FIRST TOPIC------------
def Researcher_1_node(state:State)->dict:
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


#-----------4TH NODE -> FOR RESEARCH THE SECOND TOPIC------------

def Researcher_2_node(state:State)->dict:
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
        """)
    
    chain = prompt|llm|StrOutputParser()

    final_result = chain.invoke({
        "subtopic": state["final_research_input"][1],
        "news":result})
    
    return {"search_results": [final_result]}

#-----------5TH NODE -> FOR RESEARCH THE THIRD TOPIC------------

def Researcher_3_node(state:State)->dict:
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
         """)
    
    chain = prompt|llm|StrOutputParser()

    final_result = chain.invoke({
        "subtopic": state["final_research_input"][2],
        "news":result})
    
    return {"search_results": [final_result]}

#-------------6TH NODE-> FOR COMBINE THE ALL RESULT OF RESEARCHERS NODE--------------
def combine_research_node(state:State)->dict:
    prompt = ChatPromptTemplate.from_template(
    """
      You are an expert research analyst.
      Combine the findings from all three independent research agents.

      Follow these instructions:
      - Combine related information.
      - Remove duplicate information.
      - Organize findings under meaningful headings.
      - Preserve important facts and source URLs.
      - Do not introduce unsupported information.

      If human feedback is provided, revise the combined research
      according to that feedback.

      Research Findings:
      {result}

      Human Feedback:
      {feedback}
       """)

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
    "result": state["search_results"],
    "feedback": state.get("review_feedback_2", "No feedback provided.")
     })

    return {"research_analyst": result.strip()}


#-----------------NODE 7TH -> FOR APPROVE THE FINAL COMBINE RESEARCH BY HUMAN--------------
def human_reviewer_2_node(state : State) -> dict:
    """Pause the workflow and present the combined research
       analysis to the human for review.

       Wait for the human to approve the analysis
       or provide feedback before generating the final report.
    """
    human_response = interrupt({
        "research_analyst":state["research_analyst"],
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

#-----------------NODE 8TH -> FOR GENERATE THE FINAL RESULT------------------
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

#--------------CREATE THE GRAPH----------------
graph = StateGraph(State)

#---------------ADDING THE NODES IN GRAPH-------------
graph.add_node("research_topic",research_topic_node)
graph.add_node("human_reviewer",human_reviewer_node)
graph.add_node("Researcher_1",Researcher_1_node)
graph.add_node("Researcher_2",Researcher_2_node)
graph.add_node("Researcher_3",Researcher_3_node)
graph.add_node("combine_research",combine_research_node)
graph.add_node("human_reviewer_2",human_reviewer_2_node)
graph.add_node("final_result",final_result_node)

#-----------------CREATE THE ROUTERS FOR BOTH HUAMN APPROVAL--------------

#-------------ROUTER 1St -> FOR FIRST HUMAN APPROVAL--------------
def research_approval_router(state: State):
    if state["human_approval"]:
        return ["Researcher_1", "Researcher_2", "Researcher_3"]
    else:
        return "research_topic"

#-------------ROUTER 2ND -> FOR SECOND HUMAN APPROVAL--------------
def research_approval_router_2(state: State):
    if state["human_approval_2"]:
        return "final_result"
    else:
        return "combine_research"

#--------------ADD THE EDGES IN THE GRAPH----------------------
graph.add_edge(START, "research_topic")
graph.add_edge("research_topic", "human_reviewer")

graph.add_conditional_edges(
    "human_reviewer",
    research_approval_router
)

graph.add_edge("Researcher_1", "combine_research")
graph.add_edge("Researcher_2", "combine_research")
graph.add_edge("Researcher_3", "combine_research")
graph.add_edge("combine_research", "human_reviewer_2")

graph.add_conditional_edges(
    "human_reviewer_2",
    research_approval_router_2
)

graph.add_edge("final_result", END)


#------------------COMPILE THE GRAPH---------------
memory = MemorySaver()

app = graph.compile(checkpointer=memory)

config = {
    "configurable": {
        "thread_id": "1"
    }
}


#---------------TAKING THE RESEARCH TOPIC----------------

research_count = 1

while True:

    user_topic = input("\nEnter your research topic (or 'exit' to quit): ").strip()

    if user_topic.lower() == "exit":
        break

    config = {
        "configurable": {
            "thread_id": str(research_count)
        }
    }

    response = app.invoke(
        {
            "user_topic": user_topic
        },
        config=config
    )

    #---------------INTERRUPT FOR HUMAN APPROVAL--------------

    while "__interrupt__" in response:

        interrupt_data = response["__interrupt__"][0].value

        print("\nHuman Review:")
        print("\n" + "="*50)

        if "final_research_input" in interrupt_data:

            print("       PROPOSED RESEARCH SUBTOPICS")
            print("="*50)

            for i, topic in enumerate(interrupt_data["final_research_input"], start=1):
                print(f"\n{i}. {topic}")

        elif "research_analyst" in interrupt_data:

            print("       COMBINED RESEARCH ANALYSIS")
            print("="*50)

            print(interrupt_data["research_analyst"])

        print("\n" + "-"*50)
        print(interrupt_data["instruction"])
        print("-"*50)

        human_response = input("\nApprove or give feedback: ")

        response = app.invoke(
            Command(resume=human_response),
            config=config
        )

    print("="*50)
    print("\nFinal Research Report:\n")
    print(response["final_report"])
    print("\n" + "="*50)

    research_count += 1

