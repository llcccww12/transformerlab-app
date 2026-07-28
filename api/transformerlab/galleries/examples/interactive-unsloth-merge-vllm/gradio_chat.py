"""Gradio chat UI backed by a local vLLM OpenAI-compatible server."""

import os
import gradio as gr
from openai import OpenAI

API_BASE = os.environ.get("VLLM_API_BASE", "http://127.0.0.1:8000/v1")
MODEL_NAME = os.environ.get("VLLM_MODEL_NAME", "Qwen2.5-0.5B-Instruct")

client = OpenAI(base_url=API_BASE, api_key="not-used")


def chat(message: str, history: list) -> str:
    messages = (history or []) + [{"role": "user", "content": message}]
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=512,
    )
    return response.choices[0].message.content


demo = gr.ChatInterface(
    fn=chat,
    title="LoRA-tuned Chat",
    description=f"Chatting with **{MODEL_NAME}** via vLLM",
)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
