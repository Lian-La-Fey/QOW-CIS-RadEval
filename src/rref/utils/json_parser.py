import json
import re

from json import JSONDecoder
from typing import Any

def extract_json(text: str) -> Any:
    text = text.strip()

    # remove md code fence
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    decoder = JSONDecoder()

    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue

    return None