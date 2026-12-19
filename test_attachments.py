"""
Regression tests for attachment handling in chatbot.py.

Covers text extraction, chunking, per-session storage and answering from
attached text files. All offline, no torch required (use_gpt=False).
Run with:  python test_attachments.py
"""

import os
import sys

from chatbot import Chatbot, _extract_text, _chunk_text

HERE = os.path.dirname(os.path.abspath(__file__))
MEM = os.path.join(HERE, "brain_memory_test.json")

PASS = 0
FAIL = 0


def check(label, got, expected):
    global PASS, FAIL
    if got == expected:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}\n         got:      {got!r}\n         expected: {expected!r}")


def check_true(label, condition):
    check(label, bool(condition), True)


def fresh_bot():
    if os.path.exists(MEM):
        os.remove(MEM)
    return Chatbot(os.path.join(HERE, "knowledge.json"), use_gpt=False,
                   memory_path=MEM)


def test_extract_text():
    print("text extraction")
    # Plain UTF-8 text.
    text, size = _extract_text("notes.txt", b"hello world\nsecond line\n")
    check("plain text decoded", text, "hello world\nsecond line\n")
    check("size reported", size, len(b"hello world\nsecond line\n"))

    # Latin-1 fallback (non-UTF-8 bytes, no NUL).
    text, size = _extract_text("weird.txt", b"caf\xc3\xa9\n")
    check("utf-8 preferred", text, "caf\u00e9\n")

    # Latin-1 only.
    text, size = _extract_text("latin.txt", b"\xe9\n")
    check_true("latin-1 fallback decodes", text == "\xe9\n" or "\xe9" in text)

    # Looks binary (NUL byte) -> None text.
    text, size = _extract_text("image.bin", b"\x89PNG\r\n\x1a\n\x00rest")
    check("binary -> no text", text is None, True)

    # Explicitly binary extension -> None text even if decodable.
    text, size = _extract_text("pic.png", b"fake png text")
    check("png extension -> no text", text is None, True)

    # Empty file.
    text, size = _extract_text("empty.txt", b"")
    check("empty file", text == "" and size == 0, True)


def test_chunk_text():
    print("chunking")
    short = "a short paragraph."
    check("short stays one chunk", _chunk_text(short), [short])

    long_text = "x" * 1200
    chunks = _chunk_text(long_text, size=450)
    check("long splits into 3 chunks", len(chunks), 3)
    check("first chunk size", len(chunks[0]), 450)
    check("joins back exactly", "".join(chunks), long_text)

    # Blank paragraphs skipped.
    check("blanks skipped", _chunk_text("one\n\n\n\n two\n\n"), ["one", "two"])


def test_storage_and_answer():
    print("per-session storage + answer")
    bot = fresh_bot()
    session = "s1"

    # Attach a text file, then ask about its content.
    content = ("The local-gpt project runs fully offline. "
               "It uses a BPE tokenizer trained on TinyStories. "
               "Speculative decoding verifies draft tokens in one pass.")
    kept = bot._store_attachments(session, [
        {"name": "readme.txt", "data": content.encode("utf-8")},
    ])
    check("one file kept", len(kept), 1)
    check("name kept", kept[0]["name"], "readme.txt")
    check("text kept", kept[0]["text"], content)
    check("size kept", kept[0]["size"], len(content.encode("utf-8")))
    check("stored in session", len(bot.attachments[session]), 1)

    # A second session must not see session s1's files.
    kept2 = bot._store_attachments("s2", [{"name": "x.txt", "data": b"secret" }])
    check("other session isolated", len(bot.attachments["s2"]), 1)
    check("s1 untouched", len(bot.attachments[session]), 1)

    # Answering from the attachment.
    reply, source = bot._attachment_answer("What does the project use a BPE tokenizer trained on?", session)
    check("attachment answer found", reply is not None, True)
    check("attachment source tag", "attachment (readme.txt)" in source, True)
    check("excerpt present", bool(reply) and "TinyStories" in reply, True)

    # Unrelated query matches nothing from the attachment.
    result = bot._attachment_answer("what is the capital of France", session)
    check("no attachment match -> None", result is None, True)

    # Session with no attachments -> None.
    bot2 = fresh_bot()
    check("no attachments -> None", bot2._attachment_answer("anything", "default") is None, True)

    # Binary-only attachment yields no answer.
    bot3 = fresh_bot()
    bot3._store_attachments("s3", [{"name": "pic.png", "data": b"\x89PNG fake" }])
    check("binary attachment -> None", bot3._attachment_answer("anything", "s3") is None, True)


def test_respond_includes_attachments_in_history():
    print("respond with attachments")
    bot = fresh_bot()
    content = ("Quarterly results: revenue up 12 percent, "
               "churn down to 3 percent. Product launch in March.")
    reply, source = bot.respond(
        "What happened to revenue?", session="sx",
        attachments=[{"name": "report.txt", "data": content.encode("utf-8")}])
    trace = bot.last_trace
    check("revenue answered from attachment", bool(reply) and "12 percent" in reply, True)
    check("source mentions attachment", "attachment" in source.lower(), True)

    # History remembers the user message (text only).
    msgs = bot.histories["sx"]
    check("history has user message", msgs[0][0] == "user", True)
    check("history message text", msgs[0][1] == "What happened to revenue?", True)

    # Attachments live in the per-session attachment store for follow-ups.
    check("attachments kept in session", len(bot.attachments["sx"]), 1)
    check("attachment name in session store",
          bot.attachments["sx"][0]["name"] == "report.txt", True)


def test_reset_clears_attachments():
    print("reset clears attachments")
    bot = fresh_bot()
    bot._store_attachments("sx", [{"name": "a.txt", "data": b"hi" }])
    check("attachments present", len(bot.attachments["sx"]), 1)
    bot.reset("sx")
    check("attachments cleared", bot.attachments.get("sx") == [] or "sx" not in bot.attachments, True)


def test_summarize_minecraft_log():
    print("minecraft log summary on sight")
    bot = fresh_bot()
    session = "logtest"
    log_head = ("[15:49:26] [main/INFO]: Loading Minecraft 26.3 with Fabric Loader 0.19.5\n"
                "[15:49:27] [main/INFO]: Loading 123 mods:\n"
                "[15:49:28] [main/INFO]: CPU name: Intel(R) Core(TM) i5-4590 CPU @ 3.30GHz\n"
                "[15:49:30] [main/INFO]: Found graphics adapter: ... 'Quadro P600'\n"
                "[15:50:06] [Render thread/INFO]: Connecting to chickencraft.nl, 25565\n"
                "[15:50:09] [System] [CHAT] Welcome HSN_16!\n"
                "[15:51:50] [System] [CHAT] Victory (1-0)\n")
    bot._store_attachments(session, [{"name": "latest.log", "data": log_head.encode("utf-8")}])
    summary = bot._summarize_attachments(session)
    check_true("summary mentions minecraft log", "latest.log" in summary)
    check_true("summary has mc version", "26.3" in summary)
    check_true("summary has fabric loader", "0.19.5" in summary)
    check_true("summary has mod count", "123 mods" in summary)
    check_true("summary has server", "chickencraft.nl:25565" in summary)
    check_true("summary has last chat", "Victory (1-0)" in summary)
    # On-sight: respond() should surface the summary immediately.
    reply, source = bot.respond("what does this log say?", session=session,
                                attachments=[{"name": "latest.log", "data": log_head.encode("utf-8")}])
    check_true("respond reads log on sight", "26.3" in reply and "chickencraft.nl:25565" in reply)
    check_true("reply source is attachment", "attachment" in source.lower())


def test_summarize_generic_text():
    print("generic text summary")
    bot = fresh_bot()
    session = "gt"
    text = ("Dear Sir,\n\nI am writing to complain about the widget.\n"
            "It broke after three uses and I want a refund.\n\nRegards,\nA Customer\n")
    bot._store_attachments(session, [{"name": "complaint.txt", "data": text.encode("utf-8")}])
    summary = bot._summarize_attachments(session)
    check_true("generic summary names file", "complaint.txt" in summary)
    check_true("generic summary shows lines", "Dear Sir" in summary)
    check_true("generic summary shows complaint", "refund" in summary)
    # Follow-up question without re-attaching still reads the session file.
    qans = bot._answer_attachment_question("does the customer want a refund?", session)
    check_true("follow-up answer from attachment", qans is not None and "refund" in qans[0])


def test_boot_analysis():
    print("minecraft boot analysis")
    bot = fresh_bot()

    boot_log = ("[15:49:26] [main/INFO]: Loading Minecraft 26.3 with Fabric Loader 0.19.5\n"
                "[15:50:06] [Render thread/INFO]: Connecting to chickencraft.nl, 25565\n"
                "[15:50:09] [System] [CHAT] Welcome HSN_16!\n")
    booted, verdict, details = bot._analyze_minecraft_boot(boot_log)
    check_true("boot log is booted", booted is True)
    check_true("boot verdict positive", "booted" in verdict.lower())

    crash_log = ("[15:49:26] [main/INFO]: Loading Minecraft 26.3\n"
                 "[15:49:30] [main/FATAL]: Unexpected exception\n"
                 "java.lang.OutOfMemoryError: Java heap space\n")
    booted, verdict, details = bot._analyze_minecraft_boot(crash_log)
    check_true("crash log is not booted", booted is False)
    check_true("crash verdict negative", "not" in verdict.lower() or "crashed" in verdict.lower() or "fatal" in verdict.lower())

    stuck_log = ("[15:49:26] [main/INFO]: Loading Minecraft 26.3 with Fabric Loader 0.19.5\n"
                 "[15:49:27] [main/INFO]: Loading 123 mods:\n")
    booted, verdict, details = bot._analyze_minecraft_boot(stuck_log)
    check_true("stuck log not booted yet", booted is False or booted is None)
    check_true("stuck verdict mentions loading", "loading" in verdict.lower() or "not yet" in verdict.lower())

    # Boot question through respond() returns a verdict, not a raw paste.
    reply, source = bot.respond("did minecraft boot correctly?", session="st",
                                attachments=[{"name": "latest.log", "data": boot_log.encode("utf-8")}])
    check_true("respond boot verdict", "booted" in reply.lower() or "yes" in reply.lower())
    check_true("respond boot source", "attachment" in source.lower())

    # Crash question through respond().
    reply2, source2 = bot.respond("did it crash?", session="st2",
                                  attachments=[{"name": "latest.log", "data": crash_log.encode("utf-8")}])
    check_true("respond crash verdict", "crashed" in reply2.lower() or "fatal" in reply2.lower())
    check_true("respond crash source", "attachment" in source2.lower())

    # Mixed signals: crash lines AND boot progress lines -> crash wins.
    mixed_log = (boot_log + "[15:50:10] [main/FATAL]: Unexpected exception\n"
                 "java.lang.OutOfMemoryError: Java heap space\n")
    booted, verdict, details = bot._analyze_minecraft_boot(mixed_log)
    check_true("mixed signals -> not booted", booted is False)
    check_true("mixed verdict mentions crash", "crashed" in verdict.lower() or "not boot cleanly" in verdict.lower())

    # Empty log via respond -> no crash (falls through gracefully).
    reply3, source3 = bot.respond("did it boot?", session="st3",
                                  attachments=[{"name": "empty.log", "data": b""}])
    check_true("empty log no crash", reply3 is not None)

    # Boot question on a non-minecraft log -> no crash, falls through gracefully.
    non_mc = ("[2026-10-16] [INFO]: Some random application log line\n"
              "[2026-10-16] [WARN]: Something minor\n")
    reply4, source4 = bot.respond("did it boot?", session="st4",
                                  attachments=[{"name": "app.log", "data": non_mc.encode("utf-8")}])
    check_true("non-mc boot question no crash", reply4 is not None)


def test_edge_case_attachments_no_crash():
    print("edge case attachments (empty, huge line, missing keys)")
    bot = fresh_bot()
    session = "edge"

    # Empty text attachment -> no summary, no crash.
    bot._store_attachments(session, [{"name": "empty.txt", "data": b""}])
    check("empty text no summary", bot._summarize_attachments(session) is None, True)

    # Very long single line (no newlines) -> no crash.
    huge_line = "x" * 100000
    bot._store_attachments(session, [{"name": "huge.txt", "data": huge_line.encode("utf-8")}])
    summary = bot._summarize_attachments(session)
    check_true("huge line summarized", summary is not None and "huge.txt" in summary)

    # Missing 'text' key -> no crash.
    bot._store_attachments(session, [{"name": "notext.txt"}])
    try:
        bot._summarize_attachments(session)
        check("missing text key no crash", True, True)
    except Exception:
        check("missing text key no crash", False, True)

    # None text -> no crash.
    bot._store_attachments(session, [{"name": "none.txt", "data": None}])
    try:
        bot._summarize_attachments(session)
        check("none text no crash", True, True)
    except Exception:
        check("none text no crash", False, True)

    # Boot question with empty attachment via respond -> no crash.
    reply, source = bot.respond("did it boot?", session="edge2",
                                attachments=[{"name": "blank.log", "data": b""}])
    check_true("blank log respond no crash", reply is not None)


def test_binary_attachment_no_summary():
    print("binary attachment no summary")
    bot = fresh_bot()
    session = "bin"
    bot._store_attachments(session, [{"name": "pic.png", "data": b"\x89PNG fake" }])
    check("binary produces no summary", bot._summarize_attachments(session) is None, True)


def test_attachment_summary_once_per_message():
    print("attachment summary appears once")
    bot = fresh_bot()
    reply, source = bot.respond(
        "what is blorp? what is florp", session="decomposed",
        attachments=[{"name": "notes.txt", "data": b"hello world this is a text file"}])
    check("the message was decomposed", source, "decomposed")
    check("the summary is shown once", reply.count("I've read 1 attached file"), 1)


def test_vision_optional():
    print("optional vision api")
    import vision

    os.environ.pop("GOOGLE_VISION_API_KEY", None)
    check("no key -> disabled", vision.enabled(), False)
    check("no key -> no image text", vision.describe_image(b"fake png"), None)
    check("an image is recognised", vision.is_image("cat.png", b"x"), True)
    check("a text file is not an image", vision.is_image("notes.txt", b"x"), False)

    body = {"responses": [{"labelAnnotations": [{"description": "cat"}],
                           "fullTextAnnotation": {"text": "hello"}}]}
    out = vision._format_response(body)
    check_true("labels formatted", "cat" in out)
    check_true("ocr text formatted", "hello" in out)
    check("an empty response is None", vision._format_response({"responses": [{}]}), None)

    # With a key, the HTTP call is stubbed out - nothing leaves the machine.
    original_post = vision._post
    vision._post = lambda payload, timeout=20.0: {
        "responses": [{"labelAnnotations": [{"description": "dog"}]}]}
    os.environ["GOOGLE_VISION_API_KEY"] = "test-key"
    try:
        check_true("with a key the image is described",
                   "dog" in (vision.describe_image(b"img") or ""))
    finally:
        os.environ.pop("GOOGLE_VISION_API_KEY", None)
        vision._post = original_post


def test_export_session():
    print("export session")
    import io
    import zipfile

    bot = fresh_bot()
    session = "export"
    bot.respond("hello", session=session,
                attachments=[{"name": "notes.txt", "data": b"line one\nline two\n"},
                             {"name": "../evil.bin", "data": b"\x00\x01binary"}])
    result = bot.export_session(session=session, format="zip")
    check_true("export produced an archive", result is not None)
    filename, mime, blob = result
    check("mime type", mime, "application/zip")
    check("session id is sanitised in the filename", ".." in filename, False)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        names = archive.namelist()
        check_true("conversation included", "conversation.txt" in names)
        check_true("text attachment included",
                   any(name.endswith("notes.txt") for name in names))
        binary = [name for name in names if name.endswith("evil.bin")]
        check_true("binary attachment included", bool(binary))
        if binary:
            check("binary bytes round-trip", archive.read(binary[0]), b"\x00\x01binary")

    # A very long attachment name must not break the TAR writer.
    long_name = "a" * 90 + ".txt"
    bot.respond("second", session=session,
                attachments=[{"name": long_name, "data": b"x"}])
    check_true("long names do not break tar export",
               bot.export_session(session=session, format="tar") is not None)


if __name__ == "__main__":
    test_extract_text()
    test_chunk_text()
    test_storage_and_answer()
    test_respond_includes_attachments_in_history()
    test_reset_clears_attachments()
    test_summarize_minecraft_log()
    test_summarize_generic_text()
    test_boot_analysis()
    test_edge_case_attachments_no_crash()
    test_binary_attachment_no_summary()
    test_attachment_summary_once_per_message()
    test_vision_optional()
    test_export_session()
    print()
    print(f"{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
