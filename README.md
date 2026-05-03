# AI-Powered File Organizer

An agentic Python application that uses local LLMs to read, analyze, and automatically categorize text files into logical directories. 

This project leverages local GPU inference to guarantee privacy, zero API costs, and high-speed processing. It enforces structured JSON output from the LLM to ensure predictable and safe file operations.

## Features
* **Local AI Inference:** Powered by [Ollama](https://ollama.com/), running models like LLaMA 3 entirely locally.
* **Structured Output Enforcement:** Uses JSON mode to prevent conversational hallucinations and guarantee programmatic parsing.
* **Collision Protection:** Safely renames files during transfer to prevent overwriting existing data.
* **CLI Overrides:** Supports dynamic execution via command-line arguments using `argparse`.
* **Production Logging:** Tracks all operations, network requests, and errors with timestamps.

## Architecture Context (WSL to Windows Host)
This script is designed to run in a Linux environment (like WSL/Ubuntu) while connecting to an Ollama instance hosted on the native Windows environment. It utilizes Docker's internal DNS (`host.docker.internal`) to bridge the virtual network gap.

## Prerequisites
1. **Python 3.10+**
2. **Docker Desktop** (required for WSL internal DNS resolution)
3. **Ollama** installed on the host machine.

## Installation & Setup

### 1. Configure Ollama for Cross-Network Access
By default, Windows Ollama only listens to `localhost`. To allow WSL to connect:
1. Quit Ollama from the Windows System Tray.
2. Open Windows Environment Variables.
3. Add a new System Variable:
   * **Name:** `OLLAMA_HOST`
   * **Value:** `0.0.0.0`
4. Restart Ollama.

### 2. Pull the LLM
Open your terminal and download the model weights:
```bash
ollama pull llama3
```

### 3. Setup the Python Environment
Clone this repository (or navigate to the folder), create a virtual environment, and install the dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Configuration
The application behavior is controlled by `config.json`. You can modify the target folders, categories, and default model here:
```json
{
    "inbox_dir": "Dummy_Inbox",
    "output_dir": "Organized_Files",
    "categories": ["Finance", "Technology", "Healthcare", "Personal", "Unknown"],
    "model": "llama3",
    "ollama_host": "http://host.docker.internal:11434"
}
```

## Usage

**Standard Execution:**
Run the script using the defaults in `config.json`:
```bash
python main.py
```

**Command-Line Overrides:**
You can override the configuration on the fly using CLI arguments:
```bash
python main.py --model mistral --input ./Unsorted_Docs --output ./Clean_Archive
```

## Phase 2: LangChain Integration
This project was later expanded to replace raw API calls with the LangChain framework, demonstrating advanced agentic capabilities:
* **LCEL (LangChain Expression Language):** Cleanly piping prompts into LLMs (`langchain_agent.py`).
* **Output Parsing:** Using Pydantic to force the LLM to extract unstructured bioprocessing reports into strict Python data types like floats and dictionaries (`parser_agent.py`).
* **Stateful Memory:** Implementing `RunnableWithMessageHistory` to give the AI continuous conversational context in the terminal (`memory_agent.py`).