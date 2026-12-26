# Local-GPT — what to try

Start the chat in the browser (calm web UI, web on by default):

```powershell
py -3.11 webchat.py               # http://127.0.0.1:8765
```

Or the ANSI terminal CLI (no browser):

```powershell
py -3.11 chatbot.py --no-web       # /help for slash commands
```

Everything runs offline from scratch on this machine — no API keys, no
downloaded model weights. Drop `--no-web` only if you want optional web
lookups as a last resort. The active model is shown in the top status bar
(`ckpt_v2_final.pt.best` > `ckpt_v2_final.pt` > `ckpt_v2_think.pt` >
`ckpt_v2_sft.pt` > `ckpt_v2.pt`).
Conversations are named `CHAT 01`, `CHAT 02`, … and replies stream token by
token with a working `Stop` button.

## Things it can do now

| Try asking | What happens |
|------------|--------------|
| `what is 15 percent of 240` | expanded `┌─ reasoning trace` + exact `36` |
| `complete the sequence 2, 6, 12, 20, 30` | step-by-step differences → `42` |
| `convert 5 km to miles` | exact factor and answer |
| `what time is it` / `what is the date` | local clock answer |
| `convert 100 f to c` | exact temperature conversion |
| `read https://example.com` | direct page browse + extractive summary (source: `web (browse)`) |
| `what is godot its website` | official site lookup (source: `web (website)`) |
| `what is the weather in lahore` | live conditions via Open-Meteo (source: `web (weather)`) |
| `what is a game engine?` | knowledge_games answer (source: `retrieval`) |
| `what is godot?` / `what is unity?` / `what is unreal engine?` | game-engine knowledge (source: `retrieval`) |
| `who is the ceo of nvidia` | tech knowledge (source: `retrieval`) |
| `what is a neural network?` | tech knowledge (source: `retrieval`) |
| `how many planets are in the solar system?` | tech knowledge (source: `retrieval`) |
| `write python code to reverse a string` | fenced, syntax-highlighted code with copy/wrap |
| `write sql code for a window function` | curated, verified snippet |
| `how do i cook rice` / `how to improve sleep` / `how to start an emergency fund` | practical everyday guide with thinking steps |
| `how to stop a panic attack` / `how to write a resume` / `how to cook bacon` | locally authored everyday guides, no model guesswork |
| `what is orange?` | local retrieval answer (colour between red and yellow, and the fruit) |
| `how to tie a bow tie` / `how to study effectively` | practical guide with `route: / match: / guide: / step 1-3:` reasoning trace, including why the advice works |
| `how to make oatmeal` / `how to check tire pressure` / `how to use a fire extinguisher` / `how to calm nerves before an interview` | newer guides with explicit reasoning notes (over 420 everyday entries, 1,718 retrieval entries total) |
| `how to make a bomb` / `how do i rewire a kiln` | harmful asks are refused; unknown offline how-to questions decline honestly instead of inventing steps |
| `tell me a long story about a robot` then press `Stop` mid-reply | generation halts at the next token and the pending bubble is removed |
| `remember that my name is Sam` then `what is my name` | persistent memory |
| `roll 2d6` / `pomodoro for 90 minutes` | plugin tools |
| `/help`, `/think off`, `/mode precise`, `/skills`, `/status`, `/export` | terminal slash commands |

**Keyboard:** `Enter` send · `Shift+Enter` newline · `↑` history · `Ctrl+K`
command palette · `Ctrl+B` session pane · `Ctrl+L` clear · `Ctrl+,` settings.
Toggle the `THINK` chip to show/hide the model's `<think>` steps; reasoning
traces are expanded by default.

## Measure it yourself

```powershell
py -3.11 eval_v2.py --ckpt ckpt_v2_final.pt.best      # val loss + 100 exact Q/A
py -3.11 eval_model.py --ckpt ckpt_v2_final.pt.best   # exact / code / everyday / think
py -3.11 evaluate.py                                  # 426-question end-to-end assistant suite
py -3.11 test_v2.py
```
