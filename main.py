from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage
from tavily import TavilyClient


tavily_client = TavilyClient()

@tool
def search(query:str):
    """
    This tool searches the internet and provides the results

    query: a consie specifuc search query, like you would type in a search engine
    return: a list of results
    """
    print("Searching for weather")
    print(f"This is the query {query}")

    return tavily_client.search(query=query)

llm = ChatOpenAI(model="gpt-6-luna")
weather_agent = create_agent(model=llm,tools=[search])

msg = {"messages":HumanMessage("can you list top job openings for AI engineer in hyderabad on linkedin")}

response = weather_agent.invoke(input=msg)
print(f"This is the response {response}")

def main():
    print("Hello from langchain-course!")


if __name__ == "__main__":
    main()
