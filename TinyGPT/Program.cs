if (args is ["--compare", var input, var output])
{
    Compare.Run(input, output);
    return 0;
}

var c = args.Contains("--full") ? Config.Full : Config.Small;
Module.Rng = new Random(1337);

if (!File.Exists("input.txt"))
{
    Console.Error.WriteLine("input.txt is missing. Download Tiny Shakespeare into this folder:");
    Console.Error.WriteLine("curl -O https://raw.githubusercontent.com/karpathy/ng-video-lecture/52201428ed7b46804849dea0b3ccf0de9df1a5c3/input.txt");
    return 1;
}
var text = File.ReadAllText("input.txt");

var chars = text.EnumerateRunes().Distinct().Order().ToArray();
int vocabSize = chars.Length;
var stoi = chars.Select((ch, i) => (ch, i)).ToDictionary(p => p.ch, p => p.i);
int[] Encode(string s) => [.. s.EnumerateRunes().Select(ch => stoi[ch])];
string Decode(IEnumerable<int> l) => string.Concat(l.Select(i => chars[i].ToString()));

var data = Encode(text);
int n = (int)(0.9 * data.Length);
var trainData = data[..n];
var valData = data[n..];

(int[,] X, int[,] Y) GetBatch(string split)
{
    var d = split == "train" ? trainData : valData;
    var x = new int[c.BatchSize, c.BlockSize];
    var y = new int[c.BatchSize, c.BlockSize];
    for (int b = 0; b < c.BatchSize; b++)
    {
        int i = Module.Rng.Next(d.Length - c.BlockSize);
        for (int t = 0; t < c.BlockSize; t++)
        {
            x[b, t] = d[i + t];
            y[b, t] = d[i + t + 1];
        }
    }
    return (x, y);
}

var model = new GPTLanguageModel(c, vocabSize);
Console.WriteLine($"{model.Parameters().Sum(p => p.Length) / 1e6} M parameters");

Dictionary<string, float> EstimateLoss()
{
    var o = new Dictionary<string, float>();
    (Tensor.GradEnabled, Module.Training) = (false, false);
    foreach (var split in new[] { "train", "val" })
    {
        var losses = new float[c.EvalIters];
        for (int k = 0; k < c.EvalIters; k++)
        {
            var (x, y) = GetBatch(split);
            losses[k] = model.Forward(x, y).Loss!.Data[0];
        }
        o[split] = losses.Average();
    }
    (Tensor.GradEnabled, Module.Training) = (true, true);
    return o;
}

var optimizer = new AdamW(model.Parameters(), c.LearningRate);

for (int iter = 0; iter < c.MaxIters; iter++)
{
    if (iter % c.EvalInterval == 0 || iter == c.MaxIters - 1)
    {
        var losses = EstimateLoss();
        Console.WriteLine($"step {iter}: train loss {losses["train"]:F4}, val loss {losses["val"]:F4}");
    }

    var (xb, yb) = GetBatch("train");

    var (_, loss) = model.Forward(xb, yb);
    optimizer.ZeroGrad();
    loss!.Backward();
    optimizer.Step();
}

Tensor.GradEnabled = false;
var generated = model.Generate(new int[1, 1], 500);
Console.WriteLine(Decode(Enumerable.Range(0, generated.GetLength(1)).Select(j => generated[0, j])));
return 0;
