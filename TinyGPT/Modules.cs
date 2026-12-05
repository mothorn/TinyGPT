public abstract class Module
{
    public static bool Training = true;
    public static Random Rng = new();

    public virtual IEnumerable<Tensor> Parameters() => [];

    protected static Tensor Parameter(float[] data, params int[] shape) => new(data, shape) { RequiresGrad = true };

    protected static float[] Normal(int count, float std) =>
        [.. Enumerable.Range(0, count).Select(_ => (float)(std * Math.Sqrt(-2 * Math.Log(1 - Rng.NextDouble())) * Math.Cos(2 * Math.PI * Rng.NextDouble())))];

    protected static float[] Fill(int count, float value) => [.. Enumerable.Repeat(value, count)];
}

public sealed class Linear(int inFeatures, int outFeatures, bool bias = true) : Module
{
    readonly Tensor weight = Parameter(Normal(outFeatures * inFeatures, 0.02f), outFeatures, inFeatures);
    readonly Tensor? b = bias ? Parameter(Fill(outFeatures, 0), outFeatures) : null;

    public Tensor Forward(Tensor x) => x.Linear(weight, b);
    public override IEnumerable<Tensor> Parameters() => b is null ? [weight] : [weight, b];
}

public sealed class Embedding(int numEmbeddings, int embeddingDim) : Module
{
    readonly Tensor weight = Parameter(Normal(numEmbeddings * embeddingDim, 0.02f), numEmbeddings, embeddingDim);

    public Tensor Forward(int[] idx, params int[] shape) => weight.Lookup(idx, shape);
    public override IEnumerable<Tensor> Parameters() => [weight];
}

public sealed class LayerNorm(int size) : Module
{
    readonly Tensor weight = Parameter(Fill(size, 1), size);
    readonly Tensor bias = Parameter(Fill(size, 0), size);

    public Tensor Forward(Tensor x) => x.LayerNorm(weight, bias);
    public override IEnumerable<Tensor> Parameters() => [weight, bias];
}

public sealed class Dropout(float p) : Module
{
    public Tensor Forward(Tensor x) => Training && p > 0 ? x.Dropout(p, Rng) : x;
}
