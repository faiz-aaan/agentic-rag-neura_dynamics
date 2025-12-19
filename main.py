import os
from dotenv import load_dotenv
from graph import app
from IPython.display import Image, display

# Load keys (OPENAI_API_KEY, LANGCHAIN_API_KEY, etc.)
load_dotenv()

def main():
    print("--- Senior Agent CLI (Type 'q' to quit) ---")

    config = {"configurable": {"thread_id": "1"}}

    
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["q", "quit"]:
            break
            
        for event in app.stream({"messages":["user: ", user_input]}, config=config):
            for node_name, values in event.items():
                print(f"--- Node: {node_name} ---")
                if "messages" in values:
                    print(values["messages"][-1].content)
                print("-----------------------")


if __name__ == "__main__":
    main()