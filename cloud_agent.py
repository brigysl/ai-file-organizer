import os
import logging
from dotenv import load_dotenv
from openai import OpenAI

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

def summarize_text(client: OpenAI, text: str) -> str | None:
    """Sends text to OpenAI API and asks for a concise summary."""
    logging.info("Sending text to OpenAI for summarization...")
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system", 
                    "content": "You are an expert technical writer. Provide a concise, one-sentence summary of the provided text."
                },
                {
                    "role": "user", 
                    "content": f"Please summarize the following text:\n\n{text}"
                }
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        logging.error(f"API call failed: {e}")
        return None

def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        logging.error("OPENAI_API_KEY missing from .env file.")
        return

    client = OpenAI()
    input_file = "article.txt"
    output_file = "summary.txt"

    # 1. Read the local file
    logging.info(f"Reading {input_file}...")
    article_content = read_text_file(input_file)
    
    if not article_content:
        return

    # 2. Get the summary from the API
    summary = summarize_text(client, article_content)

    if summary:
        logging.info(f"Generated Summary: {summary}")
        # 3. Write to the new file
        write_text_file(output_file, summary)

if __name__ == "__main__":
    main()