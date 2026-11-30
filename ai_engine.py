
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

# Always load .env from the project folder
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

API_KEY = os.getenv("GROQ_API_KEY", "").strip()
MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b")


def get_client():
    """Create a Groq client and give a helpful error if the key is missing."""
    if not API_KEY:
        raise ValueError(
            "Groq API key is missing. Check that your .env file is "
            "in the same folder as ai_engine.py and contains "
            "GROQ_API_KEY=your_actual_key"
        )

    return Groq(api_key=API_KEY)


def analyze_electricity_bill(bill_text, question):
    client = get_client()

    prompt = f"""
You are BillWise AI, an electricity bill analysis assistant.

Explain the bill in simple language.
Use only the information provided. Do not invent missing values.
Highlight important charges, consumption, possible savings,
and anything the customer should verify.

BILL CONTENT:
{bill_text}

USER QUESTION:
{question}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a careful and helpful electricity bill expert."
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content


def ask_billwise_ai(question, bill_history):
    client = get_client()

    prompt = f"""
You are BillWise AI, a personal electricity bill advisor.

Answer the user's question using the saved bill history below.
If the history does not contain enough information, say so clearly.
Do not invent bill amounts, units, dates, or savings.

SAVED BILL HISTORY:
{bill_history}

USER QUESTION:
{question}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful electricity usage and cost advisor."
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content
