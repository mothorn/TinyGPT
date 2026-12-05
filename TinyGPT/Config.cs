public sealed record Config(int BatchSize, int BlockSize, int MaxIters, int EvalInterval, float LearningRate, int EvalIters, int NEmbd, int NHead, int NLayer, float Dropout)
{
    public static readonly Config Full = new(64, 256, 5000, 500, 3e-4f, 200, 384, 6, 6, 0.2f);
    public static readonly Config Small = new(12, 64, 2000, 250, 1e-3f, 20, 128, 4, 4, 0f);
}
