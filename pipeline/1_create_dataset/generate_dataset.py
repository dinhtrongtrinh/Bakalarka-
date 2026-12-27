import json
import config
from intents_tree import ALZA_INTENTS
import re
import unicodedata
import time 

from openai import OpenAI
STYLES = (
    "formal",
    "colloquial",
    "no_diacritics",
    "conversational",
    "urgent"
)
SYSTEM = """
Generate synthetic Czech customer messages for an online retailer.
Return only JSON in the requested structure.
Write from the customer's perspective.
Avoid inventing store policies, customer support replies,
or real personal information.
"""

def load_intents():
    intents = []

    for main_id, category in ALZA_INTENTS.items():
        for intent in category["sub_intents"]:
            intents.append({
                "id": intent["id"],
                "title": intent["title"],
                "description": intent["description"],
                "main_id": main_id,
                "main_title": category["title"],
                "main_description": category["description"]
            })

    return intents

def provider_settings():
    provider = config.ACTIVE_PROVIDER

    if provider not in config.PROVIDERS:
        raise ValueError("Unknown provider")

    settings = config.PROVIDERS[provider]

    if settings["requires_key"] and not settings["api_key"]:
        raise ValueError("Missing API key")

    return provider, settings

def create_client(settings):
    client = OpenAI(
        api_key=settings["api_key"] or "local",
        base_url=settings["base_url"],
        timeout=config.REQUEST_TIMEOUT,
        max_retries=config.API_RETRIES,
        default_headers=settings.get("default_headers", {})
    )
    return client

def style_targets(count):
    base = count // len(STYLES)
    remainder = count % len(STYLES)

    targets = {}

    for index, style in enumerate(STYLES):
        targets[style] = base

        if index < remainder:
            targets[style] += 1

    return targets

def make_prompt(intent, missing, accepted):
    prompt = f"""
    Generate Czech customer messages for this intent:

    Intent: {intent["title"]}
    Description: {intent["description"]}
    Main category: {intent["main_title"]}
    Main description: {intent["main_description"]}

    Generate this many new messages per style:
    {json.dumps(missing)}

    Each message must contain between
    {config.MIN_WORDS_PER_MESSAGE} and
    {config.MAX_WORDS_PER_MESSAGE} words.

    Styles:
    - formal: polite standard Czech.
    - colloquial: informal Czech with natural slang.
    - no_diacritics: ASCII characters only.
    - conversational: natural customer conversation.
    - urgent: impatient requests for a quick resolution.

    Use different situations and vary message length.
    Keep each message focused on the given intent.
    Return an empty list for styles with a count of zero.

    Avoid duplicates of these accepted messages:
    {json.dumps(accepted, ensure_ascii=False)}

    Return only a JSON object with the five style names
    as keys and lists of generated messages as values.
    """

    return prompt

def request_model(client, settings, prompt):
    request = {
        "model": settings["model"],
        "messages": [
            {
                "role": "system",
                "content": SYSTEM
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    if settings["json_mode"]:
        request["response_format"] = {"type": "json_object"}

    if settings.get("max_tokens") is not None:
        request["max_tokens"] = settings["max_tokens"]

    response = client.chat.completions.create(**request)

    return response.choices[0].message.content

def parse_response(content):
    data = json.loads(content)

    if not isinstance(data, dict):
        raise ValueError("Response must be a dictionary")

    if set(data.keys()) != set(STYLES):
        raise ValueError("Invalid styles")

    for style in STYLES:
        if not isinstance(data[style], list):
            raise ValueError("Messages must be a list")

        for message in data[style]:
            if not isinstance(message, str):
                raise ValueError("Message must be a string")

    return data

def valid_sentence(text, style):
    words = text.split()

    if not any(char.isalpha() for char in text):
        return False

    if len(words) < config.MIN_WORDS_PER_MESSAGE:
        return False

    if len(words) > config.MAX_WORDS_PER_MESSAGE:
        return False

    if style == "no_diacritics" and not text.isascii():
        return False

    return True

def fingerprint(text):
    text = text.casefold()

    text = unicodedata.normalize("NFKD", text)

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    text = " ".join(re.findall(r"\w+", text))

    text = re.sub(r"\d+", "NUMBER", text)

    return text

def generate_intent(client, settings, intent, targets):
    accepted = {}

    for style in STYLES:
        accepted[style] = []

    seen = set()

    for attempt in range(config.MAX_GENERATION_ROUNDS):

        missing = {}

        for style in STYLES:
            missing[style] = targets[style] - len(accepted[style])

        if not any(missing.values()):
            break

        prompt = make_prompt(intent, missing, accepted)

        time.sleep(config.REQUEST_PAUSE)

        try:
            response = request_model(client, settings, prompt)
            data = parse_response(response)
        except (ValueError, TypeError):
            print("Invalid response, trying again")
            continue

        for style in STYLES:
            for text in data[style]:

                if len(accepted[style]) >= targets[style]:
                    break

                text = " ".join(text.split())
                key = fingerprint(text)

                if not valid_sentence(text, style):
                    continue

                if key in seen:
                    continue

                accepted[style].append(text)
                seen.add(key)

    for style in STYLES:
        if len(accepted[style]) != targets[style]:
            raise ValueError("Not enough valid messages")

    return accepted

def save_intent(output, intent, accepted, provider, settings):
    for style in STYLES:
        for text in accepted[style]:
            row = {
                "text": text,
                "intent_id": intent["id"],
                "main_intent": intent["main_id"],
                "provider": provider,
                "model": settings["model"]
            }

            output.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

def main():
    intents = load_intents()
    provider, settings = provider_settings()
    client = create_client(settings)
    targets_count = style_targets(config.SENTENCES_PER_INTENT)

    filename = f'dataset_{provider}_{settings["model"]}.jsonl'
    path = config.OUTPUT_DIR / filename

    partial_path = path.with_suffix(".partial.jsonl")

    if path.exists():
        raise FileExistsError("Dataset already exists")

    with open(partial_path, "x", encoding="utf-8") as output:
        for intent in intents:
            generated_intent = generate_intent(
                client, settings, intent, targets_count
            )

            save_intent(
                output, intent, generated_intent, provider, settings
            )

    partial_path.replace(path)

    print("Dataset successfully generated")



if __name__ == "__main__":
    main()