"""Compare Mayura translation styles. Run: python try_translate.py"""
import os
from dotenv import load_dotenv
from sarvamai import SarvamAI

load_dotenv()  # reads SARVAM_API_KEY from .env
client = SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"])

text = "I am worried I will have to pay a heavy penalty for the late payment."
for mode in ["formal", "modern-colloquial", "classic-colloquial", "code-mixed"]:
    try:
        r = client.text.translate(
            input=text,
            source_language_code="en-IN",
            target_language_code="hi-IN",
            model="mayura:v1",
            mode=mode,
        )
        print(f"\n[{mode}]\n  {r.translated_text}")
    except Exception as e:
        print(f"\n[{mode}]  ERROR: {e}")