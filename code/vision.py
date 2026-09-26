import os
import json
import base64
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq


# ============================================================
# CONFIGURATION
# ============================================================

# CHANGE THIS to the folder containing your images
IMAGE_DIR = Path(__file__).resolve().parents[1] / "dataset" / "media" / "images"

OUTPUT_FILE = Path("vision_evidence.json")

MODEL_NAME = "qwen/qwen3.8-27b"


# ============================================================
# LOAD API KEY
# ============================================================

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found in .env"
    )


client = Groq(api_key=API_KEY)


# ============================================================
# IMAGE → BASE64
# ============================================================

def image_to_data_url(image_path):

    suffix = image_path.suffix.lower()

    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }

    if suffix not in mime_types:
        raise ValueError(
            f"Unsupported image type: {suffix}"
        )

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    encoded = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    return f"data:{mime_types[suffix]};base64,{encoded}"


# ============================================================
# PROMPT
# ============================================================

PROMPT = """
You are a financial evidence extraction system.

Analyze the provided image and extract ONLY facts that are
visibly present in the image.

Do NOT make financial decisions.
Do NOT determine affordability.
Do NOT guess missing information.

Return ONLY valid JSON using exactly this structure:

{
    "document_type": null,
    "amount": null,
    "currency": null,
    "date": null,
    "merchant_or_employer": null,
    "description": null,
    "financial_facts": []
}

Rules:

1. document_type:
   Identify the type of document if visible.

2. amount:
   Extract the primary financial amount if clearly visible.
   Return a number when possible.
   If no clear amount exists, return null.

3. currency:
   Extract the currency shown.
   Examples: INR, USD, EUR, GBP, IDR.
   Return null if not visible.

4. date:
   Extract the relevant date if visible.
   Return null if not visible.

5. merchant_or_employer:
   Extract the merchant, company, employer,
   recipient, or sender if visible.

6. description:
   Give a short factual description.

7. financial_facts:
   List additional financial facts visible
   in the image.

8. NEVER invent information.

9. NEVER infer information that cannot be seen.

10. Return ONLY valid JSON.
"""


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def extract_financial_facts(image_path):

    print(f"\nProcessing: {image_path}")

    image_data_url = image_to_data_url(image_path)

    response = client.chat.completions.create(
        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": PROMPT,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url
                        },
                    },
                ],
            }
        ],

        temperature=0,

        max_completion_tokens=1024,

        response_format={
            "type": "json_object"
        },
    )

    output_text = response.choices[0].message.content

    try:
        result = json.loads(output_text)

    except json.JSONDecodeError:

        print("WARNING: Invalid JSON returned.")

        result = {
            "document_type": None,
            "amount": None,
            "currency": None,
            "date": None,
            "merchant_or_employer": None,
            "description": None,
            "financial_facts": [],
            "raw_output": output_text,
        }

    return result


# ============================================================
# FIND ALL IMAGES
# ============================================================

def find_images():

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    images = []

    for path in IMAGE_DIR.rglob("*"):

        if path.is_file() and path.suffix.lower() in extensions:
            images.append(path)

    return sorted(images)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    images = find_images()

    print("========================================")
    print("AFFORDAI VISION EXTRACTION")
    print("========================================")

    print(f"Image directory : {IMAGE_DIR}")
    print(f"Images found    : {len(images)}")

    if not images:
        raise RuntimeError(
            f"No images found in {IMAGE_DIR}"
        )

    # --------------------------------------------------------
    # Combined output
    # --------------------------------------------------------

    all_results = {}

    for index, image_path in enumerate(images, start=1):

        print(
            f"\n[{index}/{len(images)}] "
            f"{image_path}"
        )

        try:

            result = extract_financial_facts(
                image_path
            )

            # Use relative path as identifier
            image_id = str(
                image_path.relative_to(IMAGE_DIR)
            )

            all_results[image_id] = result

            print("SUCCESS")

        except Exception as e:

            print(
                f"ERROR processing {image_path}: {e}"
            )

            image_id = str(
                image_path.relative_to(IMAGE_DIR)
            )

            all_results[image_id] = {
                "error": str(e)
            }

    # --------------------------------------------------------
    # Save combined JSON
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_results,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n========================================")
    print("FINISHED")
    print("========================================")

    print(
        f"Saved results to: {OUTPUT_FILE}"
    )