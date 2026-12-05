# TinyGPT

TinyGPT is a C# port of the small GPT that Andrej Karpathy builds in his video "Let's build GPT: from scratch, in code, spelled out". It trains a character-level transformer on Tiny Shakespeare and then writes new text in the same style. It is the project that got me into language models, and it led straight to [Hyperal](https://github.com/mothorn/hyperal), the AI assistant I'm now building for my former collaborator's studio.

## Upstream

The port follows [`gpt.py`](https://github.com/karpathy/ng-video-lecture/blob/52201428ed7b46804849dea0b3ccf0de9df1a5c3/gpt.py) from [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture) at commit `52201428ed7b46804849dea0b3ccf0de9df1a5c3`, the code written in the video. It keeps the same model (`Head`, `MultiHeadAttention`, `FeedForward`, `Block`, `GPTLanguageModel`), character tokenizer, 90/10 train and validation split, weight initialization, AdamW optimizer, training loop and sampling. `Model.cs` holds the five classes, `Config.cs` the hyperparameters and `Program.cs` the rest of the script. PyTorch is replaced by three small files, `Tensor.cs` (tensors and their gradients), `Modules.cs` (the layers) and `AdamW.cs` (the optimizer), so the project needs nothing beyond the .NET standard library.

It differs from `gpt.py` in three ways:

- It runs on the CPU, and its random numbers come from .NET, so a run will not reproduce PyTorch's exact numbers.
- By default it trains a smaller model, using the CPU settings Karpathy gives in [nanoGPT's README](https://github.com/karpathy/nanoGPT#quick-start): 4 layers, 4 heads, 128 channels, a 64-character context, batches of 12, 2,000 steps, no dropout and 20 batches per loss estimate. The learning rate (1e-3) and evaluation interval (250 steps) come from nanoGPT's [Shakespeare config](https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py); the optimizer and constant learning rate stay as in `gpt.py`.
- `--full` switches to `gpt.py`'s own settings (10.8 million parameters, 6 layers, 6 heads, 384 channels, a 256-character context and 5,000 steps). These are meant for a GPU: on a Mac mini with an M2 Pro, one training step takes about 30 seconds and about 10 GB of memory, so a full run would take about two days.

## Requirements

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0)
- For the optional check against Karpathy's code: Python 3 with PyTorch and NumPy

The solution, `TinyGPT.slnx`, opens in JetBrains Rider.

## Data

Download Tiny Shakespeare (1.1 MB) into the repository folder:

```bash
curl -O https://raw.githubusercontent.com/karpathy/ng-video-lecture/52201428ed7b46804849dea0b3ccf0de9df1a5c3/input.txt
```

## Build and run

From the repository folder:

```bash
dotnet build -c Release
```

```bash
dotnet run -c Release --project TinyGPT
```

It prints the parameter count, the training and validation loss every 250 steps, and then 500 characters of generated text. The default run takes about 5 minutes on a Mac mini with an M2 Pro and reaches a validation loss of about 1.8.

```bash
dotnet run -c Release --project TinyGPT -- --full
```

## Check against Karpathy's code

`tests/compare_with_gpt.py` downloads `gpt.py` from the pinned commit and checks its SHA-256. It then runs Karpathy's script on `input.txt` up to the model, builds a small version of the model in PyTorch, gives the same weights and batch to the C# model (`Compare.cs`), and compares the loss, logits, gradients and three AdamW steps.

```bash
python3 tests/compare_with_gpt.py
```

## History

I started on 30 October 2026 and rebuilt the model in 20 small steps, one idea at a time, from a model that guesses the next character from the one before it to a full transformer with self-attention, residual connections and layer normalization. Building each piece myself is how I learned what those parts actually do. It also showed me how far a tiny model trained on one text file is from a model people can talk to, which is why I started Hyperal and fine-tune models that are already trained.

On 21 November 2026 I stopped TinyGPT to put all my time into Hyperal and deleted the source code without a backup. In December 2026 the port was rewritten from scratch with Claude Code, Anthropic's coding agent, and checked against Karpathy's code.

## Credits

- Andrej Karpathy, for the video, `gpt.py` (MIT license) and the Tiny Shakespeare file from his char-rnn project.
- MIT license ([`LICENSE`](LICENSE)), which also carries Karpathy's notice.
