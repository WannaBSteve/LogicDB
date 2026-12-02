"""OpenAI-compatible implementation of the structured model boundary."""

from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional

from openai import OpenAI

from logicdb.serving.prompts import prompt_for_task


class OpenAIModel:
    def __init__(
        self,
        model: str,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            timeout=timeout,
        )

    def generate(self, task: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        messages = prompt_for_task(task, payload)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        content = response.choices[0].message.content or "{}"
        value = json.loads(content)
        if not isinstance(value, dict):
            raise ValueError(f"model returned non-object JSON for {task}")
        return value

