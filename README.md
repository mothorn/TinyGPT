# TinyGPT

TinyGPT is a C# port of `gpt.py`, the small GPT that Andrej Karpathy writes in his lecture "Let's build GPT: from scratch, in code, spelled out", part of his [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) series. It trains a character-level transformer on Tiny Shakespeare, a 1.1 MB text file of Shakespeare, and then writes new text in the same style. It uses only the .NET standard library. In place of PyTorch it has its own tensors, automatic differentiation and AdamW optimizer, in about 420 lines of C#, and a test checks it against Karpathy's own PyTorch code.

## Background

TinyGPT is the project that got me into language models. I started it on 30 October 2026 and rebuilt Karpathy's model in C# in 20 small steps, one idea at a time, from a model that guesses the next character from the one before it to a full transformer with self-attention, residual connections and layer normalization. Building each piece myself is how I learned what those parts do. It also showed me how far a tiny model trained on one text file is from a model people can talk to. That gap is why I started [Asterow](https://github.com/mothorn/hyperal) (first called Hyperal), my own AI, where I fine-tune models that are already trained.

On 21 November 2026 I stopped TinyGPT to put all my time into Hyperal and deleted the source code without a backup. Only the list of its later steps (12 to 20) survives, inside a progress checker in this repository's first commit, `dc9bff7`. On 4 December 2026 I rebuilt TinyGPT from scratch with Claude Code as the port in this repository (see Credits). This version follows `gpt.py` class by class and comes with a test against Karpathy's code.

## What is checked

In PyTorch, `loss.backward()` computes every gradient and `torch.optim.AdamW` updates the weights. In this port each operation in `Tensor.cs` has its own hand-written backward step and `AdamW.cs` writes out the update rule, so a mistake in any of them would change the gradients or the weights without raising an error.

`tests/compare_with_gpt.py` looks for those mistakes. It downloads `gpt.py` from the pinned commit, checks its SHA-256, and runs Karpathy's script up to the point where it creates the model, so the tokenizer, the data split, the batch and the model classes on the PyTorch side are his. It then shrinks the model to 2 layers, 4 heads and 32 channels, gives the same starting weights and the same batch (4 sequences of 6 characters) to the C# model through `Compare.cs`, and compares:

- the loss at each of three training steps,
- the logits and every parameter's gradient at the first step,
- the change in every weight tensor after three AdamW steps.

Float32 results depend on the order in which numbers are added, and C# and PyTorch add them in different orders, so the test allows small differences: an absolute difference of 1e-5 for the loss, a relative difference of 1e-5 for the logits and gradients, and a relative difference of 1e-3 for the weight changes. The last limit is looser because Adam divides each update by the square root of a running average of squared gradients, and for weights whose gradients are close to zero that division magnifies rounding differences. On 5 December 2026 the largest differences were 1.2e-6 for the loss, 2.4e-7 for the logits, 5.5e-7 for the gradients and 1.2e-4 for the weight changes.

## How it works

`Model.cs` holds the five classes from `gpt.py` (`Head`, `MultiHeadAttention`, `FeedForward`, `Block` and `GPTLanguageModel`) with the same layers in the same order. `Program.cs` is the rest of the script: the character tokenizer, the 90/10 split into training and validation text, random batches, the training loop with regular loss estimates, and 500 characters of sampled text at the end. `Config.cs` holds the two sets of hyperparameters.

Three files replace PyTorch:

- `Tensor.cs` stores each tensor as a flat `float[]` with a shape. Each operation (embedding lookup, linear layer, matrix product, causal mask, softmax, ReLU, dropout, layer normalization, cross-entropy and a few more) computes its output and records a function that adds its gradient to its inputs. `Backward()` puts the recorded operations in order and runs those functions from the loss back to the weights. Linear layers, matrix products and softmax spread their loops across CPU cores with `Parallel.For`, and the inner loops use SIMD through `System.Numerics.Vector`.
- `Modules.cs` has `Linear`, `Embedding`, `LayerNorm` and `Dropout`, initialized as in `gpt.py`: weights drawn from a normal distribution with standard deviation 0.02, and biases set to zero.
- `AdamW.cs` follows PyTorch's AdamW with its default settings (betas 0.9 and 0.999, epsilon 1e-8, weight decay 0.01).

The port differs from `gpt.py` in three ways:

- It runs on the CPU, and its random numbers come from .NET's `Random` (seeded with 1337, as in `gpt.py`), so a run will not reproduce PyTorch's exact numbers.
- By default it trains a smaller model, using the CPU settings in [nanoGPT's README](https://github.com/karpathy/nanoGPT#quick-start): 4 layers, 4 heads, 128 channels, a 64-character context, batches of 12, 2,000 steps, no dropout and 20 batches per loss estimate. The learning rate (1e-3) and the evaluation interval (250 steps) come from nanoGPT's [Shakespeare config](https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py). nanoGPT decays its learning rate, while this port keeps the optimizer and constant learning rate of `gpt.py`. This model has 816,705 parameters.
- `--full` switches to the settings in `gpt.py`: 6 layers, 6 heads, 384 channels, a 256-character context, batches of 64, dropout of 0.2, 5,000 steps and a learning rate of 3e-4, for 10.8 million parameters. These are meant for a GPU. In a test on 4 December 2026 on a Mac mini with an M2 Pro, one training step took about 30 seconds and about 10 GB of memory, so a full run would take about two days.

## Build, test and run

You need the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0). The test also needs Python 3 with PyTorch and NumPy, and an internet connection to download `gpt.py`. The build and the test below were last run on 5 December 2026 on a Mac mini with an M2 Pro, with .NET SDK 10.0.404, Python 3.13.5, PyTorch 2.15.0 and NumPy 2.5.5.

Download Tiny Shakespeare (1.1 MB) into the repository folder. Git ignores this file, so it is not part of the repository.

```bash
curl -O https://raw.githubusercontent.com/karpathy/ng-video-lecture/52201428ed7b46804849dea0b3ccf0de9df1a5c3/input.txt
```

Build:

```bash
dotnet build -c Release
```

Run the test against Karpathy's code. It takes a few seconds and ends with `PASS` or `FAIL`.

```bash
python3 tests/compare_with_gpt.py
```

The run on 5 December 2026 printed:

```
loss, max absolute error: 1.2e-06 (limit 1e-05)
logits, relative error: 2.4e-07 (limit 1e-05)
gradients, worst tensor's relative error: 5.5e-07 (limit 1e-05)
updates after 3 AdamW steps, worst tensor's relative error: 1.2e-04 (limit 1e-03)
PASS
```

Train the default model and generate text:

```bash
dotnet run -c Release --project TinyGPT
```

It prints the parameter count, the training and validation loss every 250 steps, and then 500 characters of generated text. In a run on 4 December 2026 on a Mac mini with an M2 Pro, it took about 5 minutes and reached a validation loss of about 1.8.

Train with the full settings from `gpt.py`:

```bash
dotnet run -c Release --project TinyGPT -- --full
```

## Status

As of 5 December 2026 the port covers all of `gpt.py`: training, loss estimates on both splits, and sampling. It builds with no warnings, and the comparison test passes.

## Limits

- It runs only on the CPU, in float32, so the full settings from `gpt.py` are very slow.
- The test checks one batch, three optimizer steps and a model smaller than either training setting. It turns dropout off, and it does not exercise the C# tokenizer, batching or sampling, because Karpathy's code supplies the tokens. The two programs use different random number generators, so whole training runs cannot be compared step by step.
- The trained model is not saved. Each run starts from random weights, and the model is gone when the program exits.

## Credits

- Andrej Karpathy wrote `gpt.py` and the lecture it comes from. The [ng-video-lecture](https://github.com/karpathy/ng-video-lecture) README gives its license as MIT. The default settings come from his [nanoGPT](https://github.com/karpathy/nanoGPT) (MIT), and Tiny Shakespeare comes from his [char-rnn](https://github.com/karpathy/char-rnn) project (MIT).
- I made this port with Claude Code, Anthropic's coding agent. It wrote the code under my direction, and every commit in this repository lists it as a co-author. It also wrote the progress checker for my first version.

## License

MIT, in [`LICENSE`](LICENSE). The file also carries Karpathy's notice for the code this project ports.
