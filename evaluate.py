"""
evaluate.py - measure how well the assistant actually answers.

The test suite checks that each piece works. This checks that the *system*
works: it sends a set of realistic questions through the whole pipeline and
reports how many were answered by the right layer, with the right content.

    python evaluate.py                     # offline run, all categories
    python evaluate.py --web               # allow the web layer
    python evaluate.py --category math     # one category
    python evaluate.py --list-failures     # show the questions that failed
    python evaluate.py --json report.json  # machine-readable report

The question set lives in `eval/questions.json` (see `eval/README.md`):

    {"questions": [
        {"id": "math-001",
         "category": "math",
         "message": "what is 15 percent of 250",
         "expect_source": "brain/calculate",
         "expect_contains": ["37.5"],
         "expect_not_contains": []}
    ]}

A question passes when the answer came from the expected layer *and* contains
the expected content *and* contains none of the forbidden content. The exit
code is non-zero when any question fails, or when the pass rate drops below
`--min-pass`, so it can be used as a gate in a build.
"""

import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SET = os.path.join(HERE, "eval", "questions.json")


def load_questions(path):
    """Read the question set. Returns (questions, error_message)."""
    if not os.path.exists(path):
        return [], "no question set at %s" % path
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return [], "could not read %s (%s)" % (path, exc)
    questions = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(questions, list):
        return [], "%s does not contain a list of questions" % path
    return questions, None


def source_matches(actual, expected):
    """Is the layer that answered the one the question expects?

    The web layer names the provider it used ("web (wikipedia)") and the
    retriever reports its score ("retrieval (words 1.00, cov 1.00)"), so the
    comparison is made on the layer name alone. A question that expects "web"
    is satisfied by any web answer, and one that expects "brain" by any brain
    tool.
    """
    actual = (actual or "").strip()
    expected = (expected or "").strip()
    if not expected:
        return True
    base = actual.split(" (", 1)[0]
    if base == expected:
        return True
    if expected == "web" and base.startswith("web"):
        return True
    if expected == "brain" and base.startswith("brain/"):
        return True
    return False


def check_answer(reply, expected_contains, expected_not_contains):
    """Does the reply contain what it must, and none of what it must not?"""
    low = (reply or "").lower()
    missing = [needle for needle in (expected_contains or [])
               if str(needle).lower() not in low]
    forbidden = [needle for needle in (expected_not_contains or [])
                 if str(needle).lower() in low]
    return missing, forbidden


def run(questions, allow_web=False, categories=None, verbose=False):
    """Send every question through the chatbot and grade the answers."""
    from chatbot import Chatbot

    # A scratch memory file keeps the run from polluting the user's own
    # long-term memory (the memory questions need a session of their own).
    handle, memory_path = tempfile.mkstemp(prefix="local-gpt-eval-", suffix=".json")
    os.close(handle)
    os.remove(memory_path)

    bot = Chatbot(
        os.path.join(HERE, "knowledge.json"),
        use_gpt=True,
        allow_web=allow_web,
        memory_path=memory_path,
    )

    results = []
    started = time.time()
    try:
        for question in questions:
            category = question.get("category", "other")
            if categories and category not in categories:
                continue
            message = question.get("message", "")
            try:
                reply, source, _trace = bot._answer_core(
                    message, "eval", allow_web)
            except Exception as exc:            # a crash is a failure, not a stop
                reply, source = "", "error: %s" % exc
            missing, forbidden = check_answer(
                reply,
                question.get("expect_contains"),
                question.get("expect_not_contains"),
            )
            ok = (not missing and not forbidden
                  and source_matches(source, question.get("expect_source")))
            results.append({
                "id": question.get("id", ""),
                "category": category,
                "message": message,
                "source": source,
                "expected_source": question.get("expect_source", ""),
                "ok": ok,
                "missing": missing,
                "forbidden": forbidden,
                "reply": (reply or "")[:200],
            })
            if verbose and not ok:
                print("  FAIL %-22s %s" % (results[-1]["id"], message))
                print("       source %r (expected %r)"
                      % (source, question.get("expect_source", "")))
                if missing:
                    print("       missing: %s" % ", ".join(missing))
                if forbidden:
                    print("       forbidden: %s" % ", ".join(forbidden))
                print("       reply: %s" % (reply or "")[:120].replace("\n", " "))
    finally:
        try:
            os.remove(memory_path)
        except OSError:
            pass
    results.sort(key=lambda r: r["id"])
    results.append({"_elapsed": round(time.time() - started, 1)})
    return results


def report(results):
    """Print a per-category summary and return (passed, total)."""
    by_category = {}
    for row in results:
        if "_elapsed" in row:
            continue
        stats = by_category.setdefault(row["category"], [0, 0])
        stats[1] += 1
        if row["ok"]:
            stats[0] += 1

    passed = sum(s[0] for s in by_category.values())
    total = sum(s[1] for s in by_category.values())

    print("")
    print("  %-12s %6s %6s %7s" % ("category", "pass", "total", "rate"))
    print("  " + "-" * 34)
    for category in sorted(by_category):
        good, count = by_category[category]
        rate = (100.0 * good / count) if count else 0.0
        print("  %-12s %6d %6d %6.1f%%" % (category, good, count, rate))
    print("  " + "-" * 34)
    rate = (100.0 * passed / total) if total else 0.0
    print("  %-12s %6d %6d %6.1f%%" % ("TOTAL", passed, total, rate))
    return passed, total


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure how well the assistant answers a set of questions.")
    parser.add_argument("--questions", default=DEFAULT_SET,
                        help="question set to run (default: eval/questions.json)")
    parser.add_argument("--web", action="store_true",
                        help="allow the web layer (slower, needs a network)")
    parser.add_argument("--category", action="append", dest="categories",
                        help="only run this category (repeatable)")
    parser.add_argument("--limit", type=int, default=0,
                        help="run at most this many questions")
    parser.add_argument("--list-failures", action="store_true",
                        help="print every failing question")
    parser.add_argument("--json", dest="json_path", default="",
                        help="write a machine-readable report to this path")
    parser.add_argument("--min-pass", type=float, default=0.0,
                        help="fail (exit code 1) below this pass rate (0-100)")
    args = parser.parse_args(argv)

    questions, error = load_questions(args.questions)
    if error:
        print("evaluate: %s" % error)
        return 2
    if args.limit:
        questions = questions[:args.limit]

    print("evaluate: %d questions%s"
          % (len(questions), " (web enabled)" if args.web else " (offline)"))
    results = run(questions, allow_web=args.web, categories=args.categories,
                  verbose=args.list_failures)

    passed, total = report(results)

    if args.list_failures:
        failures = [r for r in results if "_elapsed" not in r and not r["ok"]]
        if failures:
            print("")
            print("  failing questions:")
            for row in failures:
                print("   [%s] %s" % (row["category"], row["message"]))

    if args.json_path:
        elapsed = next((r["_elapsed"] for r in results if "_elapsed" in r), 0)
        payload = {
            "total": total,
            "passed": passed,
            "pass_rate": round(100.0 * passed / total, 2) if total else 0.0,
            "elapsed_seconds": elapsed,
            "web": bool(args.web),
            "results": [r for r in results if "_elapsed" not in r],
        }
        try:
            with open(args.json_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            print("  report written to %s" % args.json_path)
        except OSError as exc:
            print("  could not write %s (%s)" % (args.json_path, exc))

    if args.min_pass and total:
        rate = 100.0 * passed / total
        if rate < args.min_pass:
            print("  pass rate %.1f%% is below the required %.1f%%"
                  % (rate, args.min_pass))
            return 1
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
