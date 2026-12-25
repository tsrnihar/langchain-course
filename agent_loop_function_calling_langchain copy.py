from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langsmith import traceable
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage,AIMessage,SystemMessage,ToolMessage

MAX_ITERATIONS = 10

@tool
def get_prices(item:str):
    """
    This function helps query the price of the different electronic products

    item: the product whose price we would want
    Returns price an integer. The currency is US dollars. If price isn't there in the catalogue, 
    we return -1
    """

    products = {"laptop":1000,"mouse":50,"keyboard":100}

    if item not in products.keys():
        return -1
    
    return products[item]

@tool
def apply_discount(actual_price:int,discount_tier:str):
    """
    We apply a discount to the original price of the product based on the discount tier and return 
    it rounded to the nearest integer

    actual_price: the non-discounted price of the product
    discount_tier: One of the 3 three discount tiers - gold, silver, bronze. 
    """

    discounts = {"gold":0.15,"silver":0.1,"bronze":0.05}

    discounted_price = actual_price*(1-discounts[discount_tier])

    return round(discounted_price,0)

@traceable(name="lanchain agent loop")
def run_agent(query:str):

    tools = [get_prices, apply_discount]
    tool_dict = {tool.name:tool for tool in tools}

    messages = [SystemMessage(
        """
        You need to return the final price of a product by selecting relevant tool and apply
        discount again by doing tool call.
        STRICTLY FOLLOW THE FOLLOWING:
        - THE price should be retrieved from the tool call. don't imagine
        - Always apply discount once you get the price 
        - If the user doesn't mention his discount tier ask what discount tier is applicable
        """
    ),
    HumanMessage("What is the price of the laptop given I have gold membership")]


    model = init_chat_model(model="openai:gpt-6-luna")
    
    model_with_tools = model.bind_tools(tools=tools)

    for iteration in range(1,MAX_ITERATIONS+1):

        ai_message = model_with_tools.invoke(input=messages)

        tool_considered = ai_message.tool_calls

        if not tool_considered:
            print(f"This is the final AI message: {ai_message.content}")
            return ai_message

        #Forcing only the first tool call to be executed
        first_tool_call = tool_considered[0]
        tool_name = first_tool_call.get("name")
        arguments = first_tool_call.get("args",{})
        tool_call_id = first_tool_call.get("id")

        print(f"{iteration}: This is the tool invoked {tool_name} with these argument {arguments}")

        tool_to_invoke = tool_dict[tool_name]
        observation = tool_to_invoke.invoke(arguments)

        print(f"{iteration}: The tool returned this value {observation}")

        if not isinstance(ai_message, AIMessage):
            raise TypeError(f"Expected AI message got {type(ai_message).__name__}")

        #append the ai_message as well as the Tool observation        
        messages.append(ai_message)

        #appending the observation
        messages.append(ToolMessage(content = str(observation),tool_call_id=tool_call_id))



    return ai_message


def main():
    print("Hello from langchain-course!")
    ai_message = run_agent("What is the price of the laptop given I have gold membership")
    print(ai_message)

if __name__ == "__main__":
    main()

