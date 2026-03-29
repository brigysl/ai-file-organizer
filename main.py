import argparse
import os
import shutil
import json
import logging
from pathlib import Path
from ollama import Client

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

def load_config(config_path: str = "config.json") -> dict:
    """Loads application configuration from a JSON file."""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error(f"Configuration file '{config_path}' not found. Exiting.")
        exit(1)
    except json.JSONDecodeError:
        logging.error(f"Configuration file '{config_path}' is not valid JSON. Exiting.")
        exit(1)

def read_file(filepath: str) -> str | None:
    """Opens a text file and returns its content."""
    if not os.path.exists(filepath):
        logging.error(f"File not found at '{filepath}'")
        return None
    if os.path.getsize(filepath) == 0:
        logging.warning(f"File at '{filepath}' is empty.")
        return None
    try:
        with open(filepath, 'r', encoding='utf-8') as file:
            return file.read().strip()
    except Exception as e:
        logging.error(f"Error reading file '{filepath}': {e}")
        return None

def classify_content(text: str, client: Client, model: str, categories: list) -> str:
    """Sends text to the local LLM and asks it to categorize it using JSON."""
    system_prompt = (
        f"You are a strict, automated file organizer. "
        f"Categorize the following text into exactly one of these folders: {categories}. "
        f"Respond using JSON format with a single key 'category' and the folder name as the value."
    )
    try:
        response = client.chat(model=model, messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': text}
        ], format='json')
        
        result_dict = json.loads(response['message']['content'])
        category = result_dict.get('category', 'Unknown')
        
        if category not in categories:
            category = 'Unknown'
        return category
        
    except json.JSONDecodeError:
        logging.error("AI did not return valid JSON.")
        return 'Unknown'
    except Exception as e:
        logging.error(f"Error communicating with AI: {e}")
        return 'Unknown'

def safe_move(source_path: str, dest_dir: str) -> None:
    """Moves a file safely without overwriting."""
    os.makedirs(dest_dir, exist_ok=True)
    source_file = Path(source_path)
    dest_path = Path(dest_dir) / source_file.name

    counter = 1
    while dest_path.exists():
        new_name = f"{source_file.stem}_{counter}{source_file.suffix}"
        dest_path = Path(dest_dir) / new_name
        counter += 1

    shutil.move(str(source_path), str(dest_path))
    logging.info(f"Moved: {source_file.name} -> {dest_path}")

def process_inbox(config: dict, client: Client) -> None:
    """Iterates through the inbox, classifies files, and moves them."""
    inbox_dir = config['inbox_dir']
    base_out_dir = config['output_dir']
    
    if not os.path.exists(inbox_dir):
        logging.error(f"Inbox directory '{inbox_dir}' does not exist.")
        return

    for filename in os.listdir(inbox_dir):
        filepath = os.path.join(inbox_dir, filename)
        
        if not os.path.isfile(filepath):
            continue
            
        logging.info(f"Processing: {filename}...")
        content = read_file(filepath)
        
        if content:
            category = classify_content(content, client, config['model'], config['categories'])
            safe_category = "".join(c for c in category if c.isalnum() or c in " _-")
            dest_dir = os.path.join(base_out_dir, safe_category)
            safe_move(filepath, dest_dir)
        else:
            logging.warning(f"Failed to read '{filename}'. Skipping.")

def setup_test_environment(inbox_dir: str):
    """Creates a dummy inbox and generates test files."""
    os.makedirs(inbox_dir, exist_ok=True)
    test_files = {
        "doc1_notes.txt": "Notes on setting up Python virtual environments and implementing dual certificate programs for applied Generative AI workflows.",
        "doc2_maintenance.txt": "Service schedule for the electric motorcycle and tire rotation appointment for the EV.",
        "doc3_gaming.txt": "Optimal graphics settings for Manor Lords and Arma 3 using an OLED monitor.",
        "doc4_travel.txt": "Itinerary for Cartagena and Medellín.",
        "doc5_kitchen.txt": "Descaling instructions for the coffee maker and calibration guide for the meat thermometer."
    }
    for filename, content in test_files.items():
        with open(os.path.join(inbox_dir, filename), "w", encoding="utf-8") as f:
            f.write(content)
    logging.info(f"Created {len(test_files)} test files in '{inbox_dir}'.")

if __name__ == "__main__":
    # 1. Set up the argument parser
    parser = argparse.ArgumentParser(description="AI-Powered File Organizer")
    parser.add_argument("--input", type=str, help="Override the inbox directory path")
    parser.add_argument("--output", type=str, help="Override the output directory path")
    parser.add_argument("--model", type=str, help="Override the LLM model (e.g., llama3, mistral)")
    
    # Parse the arguments provided in the terminal
    args = parser.parse_args()

    # 2. Load the base configuration from JSON
    app_config = load_config()
    
    # 3. Override JSON config with command-line arguments if they were provided
    if args.input:
        app_config['inbox_dir'] = args.input
        logging.info(f"Overriding input directory via CLI: {args.input}")
    if args.output:
        app_config['output_dir'] = args.output
        logging.info(f"Overriding output directory via CLI: {args.output}")
    if args.model:
        app_config['model'] = args.model
        logging.info(f"Overriding model via CLI: {args.model}")
    
    # 4. Initialize the client
    ollama_client = Client(host=app_config['ollama_host'])
    
    # 5. Setup test data (using whatever input/output paths are currently active)
    if os.path.exists(app_config['output_dir']):
        shutil.rmtree(app_config['output_dir'])
    setup_test_environment(app_config['inbox_dir'])
    
    # 6. Run execution
    logging.info(f"Starting AI File Organizer using model '{app_config['model']}'...")
    process_inbox(app_config, ollama_client)
    logging.info("Organization complete!")