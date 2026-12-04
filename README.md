# TinyGPT

TinyGPT was my C# rebuild of the small GPT from Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out". It's the project that got me into language models, and it led straight to [Hyperal](https://github.com/mothorn/hyperal), the AI I'm now building for my former collaborator's studio.

## What's left of it

On 21 November 2026 I dropped TinyGPT to put all my time into Hyperal, and I deleted the C# source, the .NET setup and my copy of the video. I didn't keep a backup, which I regret now. This repo holds what survived: the outline of the build and the script that tracked my progress through it.

## How I built it

I watched the video on 30 October 2026 and rebuilt it in C# in 20 steps, one idea per step. After each step, [`check_progress.py`](check_progress.py) read my code and marked the step done in my guide. The script still describes steps 12 to 20, where the model turns from a bigram model into a transformer:

| Step | What it adds |
|---|---|
| 12 | A linear layer that turns embeddings into next-character scores |
| 13 | Token and position embeddings |
| 14 | One self-attention head (scores through a transpose, then softmax) |
| 15 | Multi-head attention |
| 16 | A feed-forward layer with ReLU |
| 17 | The transformer block, used inside the model |
| 18 | Residual connections and a feed-forward layer four times wider |
| 19 | Layer normalization |
| 20 | Dropout and a setting for the number of layers |

Steps 1 to 11 covered the earlier part of the video, before attention. The guide that listed them was deleted with the code.

## What it taught me

Building it one piece at a time is how I learned what attention, residual connections and layer normalization each do. It also showed me how far a tiny model trained on one text file is from a model people can talk to. For Hyperal I skipped pretraining and fine-tuned models that were already trained, which is the second half of the same video.

## Credits

- Andrej Karpathy's video and his nanoGPT code.
- `check_progress.py` was written by Claude Code, Anthropic's coding agent, to track my steps. It reads a TinyGPT folder at `~/Source/hyperal/TinyGPT` (or `TINYGPT_DIR`), which no longer exists.
- MIT license ([`LICENSE`](LICENSE)).
