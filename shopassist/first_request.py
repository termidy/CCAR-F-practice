from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic()

MODEL = "claude-sonnet-5-5"

response = client.messages.create(
    model=MODEL,
    max_tokens=300,
    output_config={"effort": "low"},
    messages=[{
        "role": "user",
        "content": "A customer asks: can I return "
        "a jacket after 20 days? Our policy allows "
        "returns within 30 days. Answer the customer "
        "in two sentences.",
    }],
)

# The reply is in its text blocks. On current models a thinking block can come
# first, so content[0] is not always the text.
print("".join(b.text for b in response.content if b.type == "text"))
print("stop_reason:", response.stop_reason)
print("usage:", response.usage.input_tokens,
      response.usage.output_tokens)
