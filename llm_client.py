from typing import Dict, List
from openai import OpenAI

def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-3.5-turbo") -> str:
    """Generate response using OpenAI with context"""

    system_prompt = """You are an expert assistant on NASA space missions, specializing in Apollo 11, Apollo 13, and the Challenger mission.
Use the provided context from mission documents, transcripts, and reports to give accurate, detailed answers.
Always base your answers on the retrieved context. If the context doesn't contain the answer, say so clearly.
Be concise but thorough. Reference specific documents or transcripts when relevant."""

    messages = [
        {"role": "system", "content": f"{system_prompt}\n\n{context}"}
    ]

    # Add conversation history (skip the last user message — added below)
    for msg in conversation_history:
        messages.append(msg)

    messages.append({"role": "user", "content": user_message})

    client = OpenAI(api_key=openai_key)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.3,
        max_tokens=600
    )
    return response.choices[0].message.content