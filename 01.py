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


    

    



