from ollama import Client

# Explicitly point to the Windows host via Docker's DNS resolution
client = Client(host='http://host.docker.internal:11434')

# Send a prompt to the LLaMA 3 model hosted on Windows
response = client.chat(model='llama3', messages=[
    {
        'role': 'user',
        'content': 'Hello from WSL! We are routing through Docker DNS. Are you receiving this?'
    }
])

print(response['message']['content'])