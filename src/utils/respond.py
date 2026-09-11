import os
import openai
from dotenv import load_dotenv

load_dotenv()

def generate_response(system_prompt: str, user_prompt: str, llm: str = 'gpt-4o-2024-11-20') -> str:
    client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'), base_url=os.getenv('BASE_URL'))
    response = client.chat.completions.create(
        model=llm,
        messages=[
            {"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt},
        ]
    )   
    return response.choices[0].message.content