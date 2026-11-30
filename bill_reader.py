
import os
import io
import re
import json
import base64

import fitz
from PIL import Image
from pypdf import PdfReader
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

TEXT_MODEL = os.getenv(
    "GROQ_TEXT_MODEL",
    "openai/gpt-oss-120b"
)

VISION_MODEL = os.getenv(
    "GROQ_VISION_MODEL",
    "qwen/qwen3.8-27b"
)


EXTRACTION_PROMPT = """
You are an expert electricity bill data extractor.

Read the provided electricity bill and return
ONLY a valid JSON object.

Use this exact structure:

{
  "provider": null,
  "consumer_id": null,
  "bill_date": null,
  "period_start": null,
  "period_end": null,
  "due_date": null,
  "units": null,
  "amount": null,
  "tariff": null,
  "notes": ""
}

Rules:

1. Do not invent missing information.
2. Units means electricity consumed in kWh.
3. Amount means total current bill payable.
4. Tariff should be null if unavailable.
5. Dates should use YYYY-MM-DD where possible.
6. Use null for unreadable or missing values.
7. Put uncertainties in notes.
"""


def clean_json(response_text):

    response_text = re.sub(
        r"```json|```",
        "",
        response_text
    ).strip()

    start = response_text.find("{")
    end = response_text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("AI did not return valid JSON.")

    return json.loads(response_text[start:end + 1])


def encode_image(image_bytes):

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    image.thumbnail((1800, 1800))

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=85
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return "data:image/jpeg;base64," + encoded


def extract_pdf_text(file_bytes):

    reader = PdfReader(
        io.BytesIO(file_bytes)
    )

    return "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    ).strip()


def extract_scanned_pdf(file_bytes, client):

    document = fitz.open(
        stream=file_bytes,
        filetype="pdf"
    )

    if len(document) > 2:
        raise ValueError(
            "Scanned PDF is longer than 2 pages. "
            "Please upload the relevant pages separately."
        )

    content = [
        {
            "type": "text",
            "text": EXTRACTION_PROMPT
        }
    ]

    for page in document:

        pix = page.get_pixmap(
            matrix=fitz.Matrix(1.5, 1.5),
            alpha=False
        )

        image_data = pix.tobytes("png")

        content.append({
            "type": "image_url",
            "image_url": {
                "url": encode_image(image_data)
            }
        })

    document.close()

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": content
            }
        ],
        temperature=0
    )

    return clean_json(
        response.choices[0].message.content
    )


def extract_image_bill(file_bytes, client):

    content = [
        {
            "type": "text",
            "text": EXTRACTION_PROMPT
        },
        {
            "type": "image_url",
            "image_url": {
                "url": encode_image(file_bytes)
            }
        }
    ]

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": content
            }
        ],
        temperature=0
    )

    return clean_json(
        response.choices[0].message.content
    )


def extract_bill(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    client = Groq(
        api_key=os.getenv("GROQ_API_KEY")
    )

    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):

        text = extract_pdf_text(file_bytes)

        if len(text) > 80:

            response = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": EXTRACTION_PROMPT
                    },
                    {
                        "role": "user",
                        "content": text[:22000]
                    }
                ],
                temperature=0
            )

            return clean_json(
                response.choices[0].message.content
            )

        return extract_scanned_pdf(
            file_bytes,
            client
        )

    return extract_image_bill(
        file_bytes,
        client
    )
