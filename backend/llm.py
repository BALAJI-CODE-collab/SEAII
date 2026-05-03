import os
from typing import Any

from .config import ENABLE_LLM_ENV, LLM_MODEL_NAME


def _simple_explanation(angle: float) -> str:
    if angle > 0.1:
        return "Vehicle is turning right due to road curvature."
    if angle < -0.1:
        return "Vehicle is turning left due to lane geometry."
    return "Vehicle is moving straight down the lane."


def explain_prediction(angle: float) -> str:
    """Return a human-friendly explanation for a steering prediction."""
    if os.getenv(ENABLE_LLM_ENV, "false").lower() != "true":
        return _simple_explanation(angle)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME)
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=0 if os.getenv("CUDA_VISIBLE_DEVICES") else -1,
        )

        prompt = (
            f"Explain why the steering angle prediction is {angle:.3f} for a self-driving car image.")
        completion = generator(prompt, max_new_tokens=40, num_return_sequences=1)
        text = completion[0]["generated_text"].strip()
        return text
    except Exception:
        return _simple_explanation(angle)
