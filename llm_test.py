
import os
from dotenv import load_dotenv
from groq import Groq

# Load our secret API key
load_dotenv()

# Connect to Groq
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Send a question to the LLM
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in two simple sentences."
        }
    ]
)

# Print the generated answer
print(response.choices[0].message.content)
