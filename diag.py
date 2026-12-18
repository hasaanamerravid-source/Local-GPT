"""Diagnostic: which fallback is actually active, and what does it generate?"""
import os

from chatbot import Chatbot

HERE = os.path.dirname(os.path.abspath(__file__))
bot = Chatbot(os.path.join(HERE, "knowledge.json"), device="cpu")
print("token_fallback active:", bot.token_fallback is not None)
print("char fallback active :", bot.fallback is not None)
if bot.token_fallback is not None:
    for q in ["write a poem about the sea", "tell me a story about a dragon",
              "why do we dream"]:
        print(repr(q), "->", repr(bot.token_fallback.reply(q)))
if bot.fallback is not None:
    print("char model ->", repr(bot.fallback.reply("write a poem about the sea")))