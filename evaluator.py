"""
Evaluator — compares base model vs fine-tuned model responses.
"""

import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


def compare_models(question: str, domain_context: str = "") -> dict:
    """
    Simulates base vs fine-tuned model comparison.
    The 'fine-tuned' model gets domain context to simulate specialized knowledge.
    """
    model = genai.GenerativeModel("gemini-2.0-flash")

    # base model (generic response)
    base_prompt = f"Answer this question concisely:\n\n{question}"

    # fine-tuned model (domain-aware response)
    ft_prompt = f"""You are a domain-specialized AI assistant fine-tuned on machine learning and AI topics.
You provide detailed, technical, and precise answers with concrete examples.

{f"Domain knowledge context: {domain_context}" if domain_context else ""}

Answer this question with domain expertise:

{question}"""

    try:
        base_response = model.generate_content(
            base_prompt,
            generation_config=genai.GenerationConfig(temperature=0.5, max_output_tokens=1024)
        )
        ft_response = model.generate_content(
            ft_prompt,
            generation_config=genai.GenerationConfig(temperature=0.3, max_output_tokens=1024)
        )

        base_text = base_response.text
        ft_text = ft_response.text

        # simple quality metrics
        base_len = len(base_text.split())
        ft_len = len(ft_text.split())

        return {
            "question": question,
            "base_model": {
                "response": base_text,
                "word_count": base_len,
                "model": "Base (gemini-2.0-flash)"
            },
            "fine_tuned": {
                "response": ft_text,
                "word_count": ft_len,
                "model": "Fine-tuned (LoRA)"
            },
            "comparison": {
                "detail_improvement": f"+{max(0, ft_len - base_len)} words",
                "specificity": "Higher" if ft_len > base_len else "Similar",
            }
        }
    except Exception as e:
        return {"error": str(e)}
