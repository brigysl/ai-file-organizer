import os
import logging
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# Configure logging to just show warnings so it doesn't clutter our chat UI
logging.basicConfig(level=logging.WARNING)

def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY missing from .env file.")
        return

    # 1. Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)

    # 2. Create the Prompt with a History Placeholder
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful and concise AI assistant."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    # 3. Create the base LCEL chain
    chain = prompt | llm

    # 4. Set up the memory store
    # In production, this would be a database (like Redis or Postgres)
    # For this script, we just use a dictionary in RAM
    session_store = {}

    def get_session_history(session_id: str):
        if session_id not in session_store:
            session_store[session_id] = InMemoryChatMessageHistory()
        return session_store[session_id]

    # 5. Wrap the chain with the history manager
    chat_agent = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history"
    )

    print("\n--- Terminal Chatbot Started (Type 'exit' to quit) ---")
    
    # 6. The Chat Loop
    # We use a hardcoded session ID so it remembers the current conversation
    session_id = "terminal_session_1"
    
    while True:
        user_input = input("\nYou: ")
        
        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
            
        try:
            # We must pass the configurable session_id so LangChain knows which memory to load
            response = chat_agent.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}}
            )
            print(f"AI: {response.content}")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()