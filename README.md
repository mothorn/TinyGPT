# TinyGPT

TinyGPT was my rebuild, in C#, of the small GPT that Andrej Karpathy builds in his video "Let's build GPT: from scratch, in code, spelled out". It's the project that got me into language models, and it led straight to [Hyperal](https://github.com/mothorn/hyperal), the AI assistant I'm now building for my former collaborator's studio.

## What I did

I started on 30 October 2026 and rebuilt the model in 20 small steps, one idea at a time. It began as a simple model that guesses the next character from the one before it and ended as a full transformer with self-attention, residual connections and layer normalization. After each step, [`check_progress.py`](check_progress.py) read my code and marked the step done.

## What it taught me

Building each piece myself is how I learned what attention, residual connections and layer normalization actually do. It also showed me how far a tiny model trained on one text file is from a model people can talk to. That gap is why I started Hyperal, where I fine-tune models that are already trained instead of training one from scratch.

## What's left

On 21 November 2026 I stopped TinyGPT to put all my time into Hyperal, and I deleted the source code without keeping a backup. This repository keeps what survived: the progress checker, which still lists the later steps of the build.

## Credits

- Andrej Karpathy's video and his nanoGPT code.
- `check_progress.py` was written by Claude Code, Anthropic's coding agent, to track my steps.
- MIT license ([`LICENSE`](LICENSE)).
