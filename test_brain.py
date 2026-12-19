"""
Regression tests for the reasoning brain and its integration with the chatbot.

Run with:  python test_brain.py
No test framework needed - it counts its own passes and failures.
"""

import os

from brain import Brain, Calculator, GrammarEngine, KnowledgeGraph

HERE = os.path.dirname(os.path.abspath(__file__))
MEM = os.path.join(HERE, "brain_memory_test.json")

PASS = 0
FAIL = 0


def check(label, got, expected):
    global PASS, FAIL
    ok = got == expected
    if ok:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}\n         got:      {got!r}\n         expected: {expected!r}")


def check_true(label, got):
    check(label, bool(got), True)


def check_in(label, needle, haystack):
    check(label, needle in haystack, True)


def fresh_brain():
    if os.path.exists(MEM):
        os.remove(MEM)
    return Brain(memory_path=MEM)


def test_calculator():
    print("calculator")
    calc = Calculator()
    check("spoken multi-term", calc.try_solve("what is 12 plus 30 times 2"), (72, "12 + 30 * 2"))
    check("scientific", calc.try_solve("calculate sqrt(144) + 5^2"), (37, "sqrt ( 144 ) + 5 ^ 2"))
    check("percent", calc.try_solve("what is 15 percent of 200"), (30, "15 * 0.01 * 200"))
    check("precedence", calc.try_solve("what is 2 + 3 * 4 - 6 / 2"), (11, "2 + 3 * 4 - 6 / 2"))
    check("no math in prose", calc.try_solve("what is love"), (None, None))
    check("bare number is not maths", calc.try_solve("what is 2"), (None, None))
    check("division by zero", calc.try_solve("1 / 0"), (None, None))
    check("bare 'multiplied'", calc.try_solve("843282472874 multiplied 892429849"),
          (752570449931290416026, "843282472874 * 892429849"))
    check("big ints stay exact", calc.try_solve("99999999999 * 99999999999")[0],
          99999999999 * 99999999999)
    check("the ** power operator", calc.try_solve("what is 2 ** 10"),
          (1024, "2 ** 10"))
    check("thousands separators", calc.try_solve("what is 1,000 + 250"),
          (1250, "1000 + 250"))
    check("a list of numbers keeps its commas",
          calc.try_solve("min(3, 4, 5)"), (3, "min ( 3 , 4 , 5 )"))


def test_grammar():
    print("grammar")
    g = GrammarEngine()
    check("third person -s", g.correct("he go to school")[0], "he goes to school")
    check("past participle", g.correct("i have went home")[0], "i have gone home")
    check("they is -> are", g.correct("they is happy")[0], "they are happy")
    check("he are -> is", g.correct("he are late")[0], "he is late")
    check("i has -> have", g.correct("i has a dog")[0], "I have a dog")
    check("a -> an", g.correct("a apple")[0], "an apple")
    check("no false errors", g.correct("i have eaten")[1], [])
    tense, _ = g.detect_tense("she has been working here for years")
    check("tense detection", tense, "present perfect continuous")


def test_knowledge_graph():
    print("knowledge graph")
    kg = KnowledgeGraph()
    check_true("dog reaches living thing", kg.path("dog", "living thing"))
    check_true("path works in reverse", kg.path("living thing", "dog"))
    check_true("objects count as entities", "living thing" in kg.entities())
    check_true("incoming relation visible", kg.neighbours("guido van rossum"))


def test_brain():
    print("brain")
    brain = fresh_brain()

    brain.think("my name is Hasaan and I am 19 years old")
    check("name stored and extracted", brain.memory.fact("name"), "hasaan")
    check("age stored", brain.memory.fact("age"), "19")
    check("recall name", brain.think("what is my name")[0], "Your name is hasaan.")

    answer, _ = brain.think("remember that I prefer dark mode")
    check("explicit remember", answer, "I will remember: I prefer dark mode")

    brain.think("remember that I like tea and my favorite planet is Mars")
    brain.think("what do I like")
    check("'what do I like' is a recall intent", brain.last_intent, "recall")
    answer, _ = brain.think("what do I like")
    check_in("recall mentions tea", "tea", answer.lower())
    check_in("recall mentions mars", "mars", answer.lower())

    brain.think("remember that my favorite color is blue")
    brain.think("remember that my favorite food is pizza")
    check("the first favorite is kept", brain.memory.fact("favorite:color"), "blue")
    check("a second favorite is stored separately",
          brain.memory.fact("favorite:food"), "pizza")
    check_in("a favorite is recalled", "blue",
             brain.think("what is my favorite color")[0].lower())

    brain.think("my birthday is june 5")
    check("birthday stored", brain.memory.fact("birthday"), "june 5")
    check_in("birthday recalled", "june 5", brain.think("what is my birthday")[0].lower())
    check("the knowledge graph knows its entities", brain.kg.has_entity("Dogs"), True)
    check("the knowledge graph rejects strangers", brain.kg.has_entity("vibranium"), False)

    check("calculate", brain.think("what is 12 plus 30 times 2")[0], "12 + 30 * 2 = 72")

    answer, _ = brain.think("correct this: he go to school every day")
    check_in("correction offered", "he goes to school every day", answer)

    answer, _ = brain.think("how is a dog related to a living thing")
    check_in("multi-hop path", "dog", answer)
    check_in("path hops through animal", "animal", answer)

    check("define from graph", brain.think("what is hydrogen")[0], "Hydrogen: it is a gas.")

    # A plain sentence with no tool match must fall through (None) so the
    # chatbot can try the knowledge base instead.
    answer, _ = brain.think("the sky is nice today")
    check("unknown falls through", answer, None)

    os.remove(MEM)


def test_tools():
    print("extended tools")
    brain = fresh_brain()
    check("date weekday", brain.think("what day is 2026-10-10")[0],
          "2026-10-10 is a Saturday.")
    check("days between", brain.think("how many days between 2020-01-01 and 2021-01-01")[0],
          "There are 366 days between 2020-01-01 and 2021-01-01 (52 weeks and 2 days).")
    check("convert length", brain.think("convert 5 km to miles")[0],
          "5 km = 3.10686 miles.")
    check("convert temperature", brain.think("convert 100 f to c")[0],
          "100 degrees F = 37.7778 degrees C.")
    check("convert time", brain.think("convert 2 hours to minutes")[0],
          "2 hours = 120 minutes.")
    check("convert speed", brain.think("convert 60 mph to km/h")[0],
          "60 mph = 96.5606 kmh.")
    check("prime yes", brain.think("is 17 a prime number")[0], "17 is a prime number.")
    check("nth prime", brain.think("what is the 10th prime")[0],
          "The 10th prime number is 29.")
    check("factorial", brain.think("factorial of 5")[0], "5! = 120.")
    check("fibonacci", brain.think("fibonacci 10")[0], "Fibonacci number 10 is 55.")
    check("gcd", brain.think("gcd of 12 and 18")[0],
          "The greatest common divisor of 12 and 18 is 6.")
    check("list average", brain.think("average of 3, 7, 10")[0], "The average is 6.66667.")
    check("list sort", brain.think("sort 5 2 9 1")[0], "Sorted: 1, 2, 5, 9.")
    check("text reverse", brain.think("reverse the word stressed")[0], "Reversed: desserts")
    check("is-a yes", brain.think("is a dog an animal")[0],
          "Yes. A dog is an animal (dog -> animal).")
    check("is-a no", brain.think("is a whale a fish")[0],
          "No. A whale is a mammal, not a fish.")
    check_true("capabilities listed", "Arithmetic" in brain.think("what can you do")[0])
    if os.path.exists(MEM):
        os.remove(MEM)


def test_chatbot():
    print("chatbot integration")
    from chatbot import Chatbot

    # Use the throwaway test memory file, never the live brain_memory.json, so
    # running the tests cannot wipe a running chatbot's stored facts.
    if os.path.exists(MEM):
        os.remove(MEM)
    bot = Chatbot(os.path.join(HERE, "knowledge.json"), use_gpt=False, memory_path=MEM)

    check("greeting via retrieval", bot.respond("hello")[1].split(" ")[0], "retrieval")
    check("arithmetic via brain", bot.respond("what is 2 + 2")[1], "brain/calculate")
    check_in("grammar via brain",
             "goes", bot.respond("correct this: he go home")[0])

    bot.respond("my name is Sam")
    check("memory persists in chatbot", bot.respond("what is my name")[0], "Your name is sam.")

    check("definition prefers knowledge base",
          bot.respond("what is a dog")[1].split(" ")[0], "retrieval")

    if os.path.exists(MEM):
        os.remove(MEM)


if __name__ == "__main__":
    test_calculator()
    test_grammar()
    test_knowledge_graph()
    test_brain()
    test_tools()
    test_chatbot()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)
