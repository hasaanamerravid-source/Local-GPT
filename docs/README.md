# Documentation

This directory is the technical documentation for local-gpt: a GPT language
model written from scratch in PyTorch and run entirely offline, plus a
dependency-free browser chat interface around it.

The root [README](../README.md) is the tour. These pages are the reference:
every function, flag, default and number below was read out of the code, not
recalled from memory. If a page and the code disagree, the code is right and
the page is a bug.

## The pages

| Page | What it covers |
|------|----------------|
| [Architecture](architecture.md) | The layer stack, the module map, the retrieval design, the brain's tools, the web providers, the model, the extension points, the training pipeline |
| [The answer pipeline](pipeline.md) | One message traced through the system, function by function, with the real source tags and trace lines |
| [Extending](extending.md) | Writing a skill, writing a plugin, adding a code snippet, adding a knowledge entry, adding a brain tool |
| [Training](training.md) | Preparing data, the tokenizer, resuming, the checkpoint format, the learning-rate schedule, hardware notes |
| [The web interface](web-ui.md) | The files in `webui/`, the settings pages, the HTTP API, sessions, attachments, export |

## Entry points

| Command | What it runs |
|---------|--------------|
| `python chatbot.py` | The terminal chat |
| `python webchat.py` | The local web server on `http://127.0.0.1:8765` |
| `python generate.py --prompt "…"` | Sampling straight from a checkpoint |
| `python train_lm.py --minutes 45` | Resumable token-model training |
| `python prepare_data.py` | Building the tokenizer and the token files |

After `pip install .` the first two are also available as the console commands
`local-gpt-chat` and `local-gpt-web`.

## Conventions used here

* Command blocks are copy-pasteable and name the interpreter. On Windows that
  is `py -3.11`; on Linux and macOS it is `python3.11` or `python`.
* Code blocks carry a language tag.
* Defaults are quoted as the code writes them, including the flag that changes
  them.
* Paths are relative to the repository root.

## Reading the code

The project is a flat set of top-level modules with no package directory, so
the module names in these pages are importable names:

```python
import chatbot
import codegen
import web_search
```

The three heaviest entry points are `chatbot.py` (the pipeline),
`brain.py` (the tools) and `model.py` (the network).
