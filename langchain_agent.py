import os
import logging
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

def read_text_file(filepath: str) -> str | None:
    """Reads content from a text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as file:
            return file.read().strip()
    except FileNotFoundError:
        logging.error(f"File not found: {filepath}")
        return None
    except Exception as e:
        logging.error(f"Error reading {filepath}: {e}")
        return None

def write_text_file(filepath: str, content: str) -> None:
    """Writes content to a text file."""
    try:
        with open(filepath, 'w', encoding='utf-8') as file:
            file.write(content)
        logging.info(f"Successfully saved summary to {filepath}")
    except Exception as e:
        logging.error(f"Error writing to {filepath}: {e}")

def summarize_text_langchain(text: str) -> str | None:
    """Uses LangChain to summarize text via a structured prompt."""
    logging.info("Sending text to LangChain for summarization...")
    try:
        # 1. Initialize the Chat Model (it automatically finds your .env key)
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

        # 2. Create a reusable Prompt Template
        # Notice the {document_text} variable. LangChain will inject our text here.
        prompt = PromptTemplate.from_template(
            "You are an expert technical writer. Provide a concise, one-sentence summary of the following text:\n\n{document_text}"
        )

        # 3. Build the Chain using LCEL
        # This literally says: "Take the prompt, format it, and pipe it into the LLM"
        chain = prompt | llm

        # 4. Invoke the chain with our actual text
        response = chain.invoke({"document_text": text})
        
        # LangChain returns a rich Message object, so we extract just the string content
        return response.content

    except Exception as e:
        logging.error(f"LangChain execution failed: {e}")
        return None

def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        logging.error("OPENAI_API_KEY missing from .env file.")
        return

    input_file = "article.txt"
    output_file = "langchain_summary.txt"

    logging.info(f"Reading {input_file}...")
    article_content = read_text_file(input_file)
    
    if not article_content:
        return

    summary = summarize_text_langchain(article_content)

    if summary:
        logging.info(f"Generated Summary via LangChain: {summary}")
        write_text_file(output_file, summary)

if __name__ == "__main__":
    main()