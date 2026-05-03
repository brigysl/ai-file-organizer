import os
import logging
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# 1. Define our target data structure using Pydantic
class BatchReport(BaseModel):
    batch_id: str = Field(description="The unique alphanumeric identifier for the batch.")
    max_pressure_psi: float = Field(description="The maximum pressure reached in PSI. Must be a number.")
    status: str = Field(description="The final status of the batch (e.g., Completed, Failed, Pending).")

def read_text_file(filepath: str) -> str | None:
    try:
        with open(filepath, 'r', encoding='utf-8') as file:
            return file.read().strip()
    except Exception as e:
        logging.error(f"Error reading {filepath}: {e}")
        return None

def main():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        logging.error("OPENAI_API_KEY missing from .env file.")
        return

    # Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

    # 2. Set up the Pydantic parser based on our class
    parser = PydanticOutputParser(pydantic_object=BatchReport)

    # 3. Create the prompt template
    # Notice we inject {format_instructions} which LangChain auto-generates based on our Pydantic class
    prompt = PromptTemplate(
        template="Extract the required information from the following bioprocessing report.\n\n{format_instructions}\n\nReport:\n{report_text}",
        input_variables=["report_text"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    # 4. Build the chain: Prompt -> LLM -> Parser
    chain = prompt | llm | parser

    input_file = "batch_report.txt"
    logging.info(f"Reading {input_file}...")
    report_content = read_text_file(input_file)
    
    if not report_content:
        return

    logging.info("Sending report to LangChain for extraction...")
    
    try:
        # 5. Invoke the chain! The parser ensures the output is our BatchReport object
        extracted_data = chain.invoke({"report_text": report_content})
        
        logging.info("Extraction Successful!")
        
        # PROOF: Let's interact with it like a normal Python object
        print("\n--- PARSED DATA (Native Python Object) ---")
        print(f"Batch ID: {extracted_data.batch_id}")
        print(f"Max Pressure: {extracted_data.max_pressure_psi} (Type: {type(extracted_data.max_pressure_psi)})")
        print(f"Status: {extracted_data.status}")
        print("------------------------------------------\n")
        
        # We can also easily convert it to a standard dictionary
        data_dict = extracted_data.model_dump()
        logging.info(f"As a standard dictionary: {data_dict}")

    except Exception as e:
        logging.error(f"LangChain execution failed: {e}")

if __name__ == "__main__":
    main()