"""Quick smoke test: hit the local web chat with a few messages."""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8765/api/chat"


def ask(message):
    req = urllib.request.Request(
        BASE,
        data=json.dumps({"message": message}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        data = json.load(response)
    source = data.get("source", "?")
    reply = data.get("reply", "")[:300].replace("\n", " ")
    print("Q:", message)
    print("   [%s] %s" % (source, reply))
    print()


def main():
    messages = sys.argv[1:] or [
        "wow",
        "i dont thik",
        "who are you",
        "hello",
        "2 + 2",
        "what is the meaning of life",
    ]
    for message in messages:
        ask(message)


if __name__ == "__main__":
    main()