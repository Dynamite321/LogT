"""Clients for the OpenAI-compatible model servers (vLLM, or the Z.AI API for GLM-4.5V).

Each model has a role, and each role reads its server URL from an environment variable:

    role              model in the paper          variable               default
    qa_generator      Qwen2.5-VL-72B-Instruct     QA_GENERATOR_BASE      http://localhost:18902/v1
    vlm               GLM-4.5V                    VLM_BASE               http://localhost:18901/v1
    chain_generator   gpt-oss-120b                CHAIN_GENERATOR_BASE   http://localhost:18903/v1
    sampler           Qwen2.5-VL-7B-Instruct      LLM_GENERATOR_BASE     http://localhost:18904/v1
    answer_judge      gpt-oss-120b                LLM_JUDGE_BASE         http://localhost:18903/v1

The vlm role (QA judge, captions, chain selection, traces, refinement) can use the Z.AI API instead of a local
server: set VLM_BACKEND=zai and ZAI_API_KEY (and optionally ZAI_MODEL_NAME, default glm-4.5v).
QA_GENERATOR_BASE may list several comma-separated URLs (replicas of the same model).
"""

import logging
import os
import re
import time
from functools import lru_cache

import requests
from openai import OpenAI

logger = logging.getLogger(__name__)

ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"

# role -> (environment variable, default URL, how the role's model is asked to think)
ROLES = {
    "qa_generator": ("QA_GENERATOR_BASE", "http://localhost:18902/v1", "chat_template"),
    "vlm": ("VLM_BASE", "http://localhost:18901/v1", "chat_template"),
    "chain_generator": ("CHAIN_GENERATOR_BASE", "http://localhost:18903/v1", "reasoning_effort"),
    "sampler": ("LLM_GENERATOR_BASE", "http://localhost:18904/v1", None),
    "answer_judge": ("LLM_JUDGE_BASE", "http://localhost:18903/v1", None),
}


def strip_box_tokens(text):
    """Remove the <|begin_of_box|> / <|end_of_box|> markers GLM-4.5V puts around its final answer."""
    return text.replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "")


def _text(value):
    if isinstance(value, list):
        value = "".join(item.get("text", "") if isinstance(item, dict) else str(item) for item in value)
    return str(value or "").strip()


class LLMClient:
    """Chat client for one server.

    thinking_style says how `thinking` is passed to the server:
      "chat_template":    extra_body.chat_template_kwargs.enable_thinking (Qwen / GLM on vLLM)
      "reasoning_effort": extra_body.reasoning_effort = "medium" (gpt-oss; always thinks)
      "zai":              extra_body.thinking.type (GLM on the Z.AI API)
      None:               nothing is passed
    """

    def __init__(self, base_url, model=None, api_key="EMPTY", thinking_style=None, max_retries=1, timeout=300.0):
        self.base_url = base_url.rstrip("/")
        self.thinking_style = thinking_style
        self.max_retries = max_retries
        self.timeout = timeout
        self.client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=timeout)
        self.model = model or served_model(self.base_url)

    def chat(self, messages, temperature, seed=None, top_p=None, thinking=False, reasoning_fallback=False):
        """Return (content, reasoning). With reasoning_fallback, an empty content is replaced by the reasoning."""
        kwargs = {"model": self.model, "messages": messages, "temperature": temperature, "timeout": self.timeout}
        if top_p is not None:
            kwargs["top_p"] = top_p
        if seed is not None:
            kwargs["seed"] = seed
        if self.thinking_style == "chat_template":
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking}}
        elif self.thinking_style == "reasoning_effort":
            kwargs["extra_body"] = {"reasoning_effort": "medium"}
        elif self.thinking_style == "zai":
            kwargs["extra_body"] = {"thinking": {"type": "enabled" if thinking else "disabled"}}

        for attempt in range(self.max_retries):
            try:
                message = self.client.chat.completions.create(**kwargs).choices[0].message
                break
            except Exception as e:
                if "1301" in str(e) or "contentFilter" in str(e):  # Z.AI content filter: retrying will not help
                    raise
                if attempt == self.max_retries - 1:
                    raise
                wait = min(2**attempt * 2, 60)
                logger.warning(f"Request failed (attempt {attempt + 1}/{self.max_retries}): {e}. Retrying in {wait}s")
                time.sleep(wait)

        reasoning = _text(getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None))
        content = _text(message.content)
        if not content and reasoning_fallback:
            content = reasoning
        return content, reasoning


def served_model(base_url):
    """Name of the (first) model a vLLM server serves. Exits if the server cannot be reached."""
    try:
        response = requests.get(f"{base_url.rstrip('/')}/models", timeout=10)
        response.raise_for_status()
        return response.json()["data"][0]["id"]
    except Exception as e:
        raise SystemExit(f"Cannot get the served model from {base_url}: {e}") from e


def _role_urls(role):
    env, default, _ = ROLES[role]
    return [url.strip() for url in os.environ.get(env, default).split(",") if url.strip()]


def _uses_zai(role):
    return role == "vlm" and os.environ.get("VLM_BACKEND", "vllm") == "zai"


@lru_cache(maxsize=None)
def get_clients(role):
    """Clients for every server of a role. Created lazily, once per process (worker processes create their own)."""
    if _uses_zai(role):
        api_key = os.environ.get("ZAI_API_KEY")
        if not api_key:
            raise SystemExit("VLM_BACKEND=zai needs ZAI_API_KEY")
        model = os.environ.get("ZAI_MODEL_NAME", "glm-4.5v")
        return [LLMClient(ZAI_BASE_URL, model=model, api_key=api_key, thinking_style="zai", max_retries=5)]
    _, _, thinking_style = ROLES[role]
    return [LLMClient(url, thinking_style=thinking_style) for url in _role_urls(role)]


def get_client(role):
    return get_clients(role)[0]


def check_servers(*roles):
    """Exit early, with a clear message, if a server needed by this stage is down. Call it before starting workers."""
    for role in roles:
        if _uses_zai(role):
            if not os.environ.get("ZAI_API_KEY"):
                raise SystemExit("VLM_BACKEND=zai needs ZAI_API_KEY")
            logger.info(f"{role}: Z.AI API ({os.environ.get('ZAI_MODEL_NAME', 'glm-4.5v')})")
            continue
        for url in _role_urls(role):
            logger.info(f"{role}: {served_model(url)} at {url}")


def build_messages(system_prompt, prompt, images=()):
    """System + user message. Each <image> in `prompt` is replaced, in order, by the next base64 JPEG of `images`."""
    system = {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
    if not images:
        return [system, {"role": "user", "content": [{"type": "text", "text": prompt}]}]
    content = []
    image_iter = iter(images)
    for segment in re.split("(<image>)", prompt):
        if segment == "<image>":
            content.append(image_message_part(next(image_iter)))
        elif segment:
            content.append({"type": "text", "text": segment})
    return [system, {"role": "user", "content": content}]


def image_message_part(encoded_image):
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"}}
