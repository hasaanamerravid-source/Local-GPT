"""plugins.py - a tiny plugin API that extends the brain at startup.

Drop a Python file into the `plugins/` folder and it becomes a tool the brain
can call. Two styles are understood; pick one per file:

    # style 1: a PLUGIN dict
    PLUGIN = {
        "name": "dice",
        "description": "roll dice like 'roll 2d6'",
        "triggers": ("roll", "dice"),
        "match": callable(text_lower) -> bool,      # optional
        "handle": callable(text, brain, trace) -> str | None,
    }

    # style 2: module-level attributes
    NAME = "dice"
    DESCRIPTION = "..."
    TRIGGERS = ("roll", "dice")
    def match(text_lower): ...                       # optional
    def handle(text, brain, trace) -> str | None: ...

``handle`` receives the raw message, the Brain (for memory/calculator/etc.) and
the trace list. Returning None means "I do not actually answer this" and the
brain falls through to the next tool - so a plugin can be cautious instead of
wrong. A plugin that crashes on import is skipped, and a handler that raises
mid-answer simply yields no answer; plugins can never take the brain down.
"""

import importlib.util
import os
import re


class PluginManager:
    """Discover and drive `plugins/*.py`."""

    def __init__(self, directory):
        self.directory = directory
        self.plugins = {}                      # name -> normalized plugin dict
        self._load()

    # -- loading -----------------------------------------------------------

    def _load(self):
        if not os.path.isdir(self.directory):
            return
        for name in sorted(os.listdir(self.directory)):
            if not name.endswith(".py") or name == "__init__.py":
                continue
            module = self._import(os.path.join(self.directory, name), name)
            if module is None:
                continue
            plugin = self._normalize(module, name[:-3])
            if plugin is not None:
                self.plugins[plugin["name"]] = plugin

    @staticmethod
    def _import(path, filename):
        import sys

        name = "localgpt_plugin_" + filename[:-3]
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                return None
            module = importlib.util.module_from_spec(spec)
            # Executing the module without registering it breaks plugins that
            # use dataclasses, pickling or `import` of themselves (they look
            # their own module up in sys.modules).
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module
        except Exception:
            sys.modules.pop(name, None)
            return None                        # a broken plugin is skipped, never fatal

    @staticmethod
    def _normalize(module, fallback_name):
        if hasattr(module, "PLUGIN") and isinstance(module.PLUGIN, dict):
            p = module.PLUGIN
            name = str(p.get("name") or fallback_name)
            return {
                "name": name,
                "description": str(p.get("description", "")),
                "triggers": tuple(p.get("triggers", ())),
                "match": p.get("match") if callable(p.get("match")) else None,
                "handle": p.get("handle") if callable(p.get("handle")) else None,
            }
        if callable(getattr(module, "handle", None)):
            return {
                "name": str(getattr(module, "NAME", None) or fallback_name),
                "description": str(getattr(module, "DESCRIPTION", "")),
                "triggers": tuple(getattr(module, "TRIGGERS", ())),
                "match": getattr(module, "match", None)
                         if callable(getattr(module, "match", None)) else None,
                "handle": module.handle,
            }
        return None

    # -- matching and running ---------------------------------------------

    def matches(self, text):
        """Return [(name, plugin)] for every plugin that claims the text."""
        low = text.lower()
        out = []
        for name, plugin in self.plugins.items():
            if self._claims(plugin, low):
                out.append((name, plugin))
        return out

    @staticmethod
    def _claims(plugin, low):
        if plugin["match"] is not None:
            try:
                if plugin["match"](low):
                    return True
            except Exception:
                pass
        for trigger in plugin["triggers"]:
            # Whole-word match: a trigger like "die" must not fire on "diet".
            if re.search(r"(?<![a-z0-9])" + re.escape(trigger) + r"(?![a-z0-9])", low):
                return True
        return False

    def handle(self, name, text, brain, trace):
        plugin = self.plugins.get(name)
        if plugin is None or not callable(plugin["handle"]):
            return None
        try:
            return plugin["handle"](text, brain, trace)
        except Exception as exc:
            # A crashing plugin must never take the caller down with it.
            trace.append(f"plugin:{name}: handler raised {type(exc).__name__}")
            return None