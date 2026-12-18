"""
Regression tests for the skills framework and the plugin API.

Run with:  python test_skills.py
No test framework needed - it counts its own passes and failures.
"""

import os
import shutil
import tempfile

from brain import Brain
from plugins import PluginManager
from skills import SkillsEngine

HERE = os.path.dirname(os.path.abspath(__file__))
SKILLS_DIR = os.path.join(HERE, "skills")
PLUGINS_DIR = os.path.join(HERE, "plugins")
KNOWLEDGE = os.path.join(HERE, "knowledge.json")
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


def test_skill_engine():
    print("skill engine")
    engine = SkillsEngine(SKILLS_DIR)
    check_true("skills folder loads at least 3 skills", len(engine.skills) >= 3)
    for skill in engine.skills:
        check_true(f"skill {skill['id']} has a body",
                   skill["id"] and skill["body"].strip())
        check_true(f"skill {skill['id']} has triggers", bool(skill["triggers"]))
    recipe = engine.match("how do i cook pasta")
    check_true("'how do i cook pasta' matches a skill", recipe is not None)
    if recipe:
        check_in("recipe skill is the match", "recipe", recipe["id"])
    calm = engine.match("can you help me calm down")
    check_true("'calm down' matches a skill", calm is not None)
    none = engine.match("tell me a joke about penguins")
    check("unrelated text matches nothing", none, None)
    rendered = engine.render(engine.skills[0], "anything")
    check_in("rendered answer contains the guide",
             "guide", rendered.lower())


def test_skill_missing_folder():
    print("skill engine, missing folder")
    engine = SkillsEngine(os.path.join(tempfile.gettempdir(), "no-such-skills-dir"))
    check("missing folder loads no skills", engine.skills, [])
    check("missing folder matches nothing", engine.match("anything"), None)


def test_skill_folder_hygiene():
    print("skill engine, folder hygiene")
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as handle:
            handle.write("# How to add a skill\n\nJust write a markdown file here.\n")
        with open(os.path.join(tmp, "notriggers.md"), "w", encoding="utf-8") as handle:
            handle.write("---\nid: inert\ntriggers:\n---\nNo triggers here.\n")
        with open(os.path.join(tmp, "good.md"), "w", encoding="utf-8") as handle:
            handle.write("---\nid: good\ntriggers:\n  - goodword\n---\nA real skill.\n")
        engine = SkillsEngine(tmp)
        ids = [skill["id"] for skill in engine.skills]
        check("README is not loaded as a skill", "README" in ids, False)
        check("a skill with no triggers is skipped", "inert" in ids, False)
        check("a real skill still loads", "good" in ids, True)


def test_plugin_manager():
    print("plugin manager")
    manager = PluginManager(PLUGINS_DIR)
    check_true("plugins folder loads at least 2 plugins", len(manager.plugins) >= 2)
    check_true("dice plugin present", "dice" in manager.plugins)
    check_true("pomodoro plugin present", "pomodoro" in manager.plugins)
    hits = manager.matches("roll 2d6 please")
    names = [name for name, _ in hits]
    check_true("dice claims 'roll 2d6'", "dice" in names)
    answer = manager.handle("dice", "roll 2d6", None, [])
    check_true("dice handler returns an answer", isinstance(answer, str) and answer)
    check_in("dice answer names the die", "d6", answer)
    answer = manager.handle("pomodoro", "pomodoro for 90 minutes", None, [])
    check_true("pomodoro handler returns an answer", answer)
    check_in("pomodoro plan is 90 minutes", "90", answer)
    check_in("pomodoro plan has breaks", "break", answer)


def test_plugin_handlers_fall_through():
    print("plugin manager, graceful degradation")
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "broken.py"), "w", encoding="utf-8") as handle:
            handle.write("raise RuntimeError('boom')\n")
        with open(os.path.join(tmp, "raisey.py"), "w", encoding="utf-8") as handle:
            handle.write(
                "NAME = 'raisey'\n"
                "def match(text):\n"
                "    return 'raisey' in text\n"
                "def handle(text, brain, trace):\n"
                "    raise ValueError('nope')\n"
            )
        manager = PluginManager(tmp)
        check("broken module is skipped", "broken" not in manager.plugins, True)
        check_true("working module still loads next to a broken one",
                   "raisey" in manager.plugins)
        check("raising handler yields None through the manager",
              manager.handle("raisey", "raisey now", None, []), None)


def test_brain_integration():
    print("brain integration")
    brain = fresh_brain()
    answer, trace = brain.think("roll 2d6")
    check_true("roll 2d6 answers", bool(answer))
    check_in("roll 2d6 mentions the die", "d6", answer)
    check_in("plugin intent recorded", "plugin:dice", str(trace))

    answer, trace = brain.think("how do i cook pasta")
    check_true("how do i cook pasta answers via skill", bool(answer))
    check_in("skill answer says guide", "guide", answer.lower())
    check_in("skill intent recorded", "intent: skill", str(trace))

    answer, _ = brain.think("pomodoro for 60 minutes")
    check_true("pomodoro answers via plugin", bool(answer))
    check_in("pomodoro answer has blocks", "work", answer)

    # Core tools must keep precedence over skills and plugins.
    answer, _ = brain.think("what is 12 plus 30 times 2")
    check_in("math still wins over skills/plugins", "72", answer)
    answer, _ = brain.think("is a dog an animal")
    check_in("knowledge graph still answers", "dog", answer.lower())

    answer, _ = brain.think("what can you do")
    check_in("capabilities lists skills", "Skills:", answer)
    check_in("capabilities lists plugins", "Plugins:", answer)
    check_in("capabilities keeps the core blurb", "Arithmetic", answer)
    if os.path.exists(MEM):
        os.remove(MEM)


def test_chatbot_priority():
    print("chatbot integration")
    from chatbot import Chatbot
    if os.path.exists(MEM):
        os.remove(MEM)
    bot = Chatbot(KNOWLEDGE, use_gpt=False, memory_path=MEM)
    reply, source = bot.respond("roll 2d6")
    check("plugin answers are surfaced by the chatbot",
          str(source), "brain/plugin:dice")
    check_in("chatbot reply carries the dice result", "d6", reply)
    reply, source = bot.respond("how do i cook pasta")
    check("skill answers are surfaced by the chatbot", str(source), "brain/skill")
    check_in("chatbot reply carries the guide", "guide", reply.lower())
    if os.path.exists(MEM):
        os.remove(MEM)


if __name__ == "__main__":
    test_skill_engine()
    test_skill_missing_folder()
    test_skill_folder_hygiene()
    test_plugin_manager()
    test_plugin_handlers_fall_through()
    test_brain_integration()
    test_chatbot_priority()
    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)