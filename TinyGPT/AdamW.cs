public sealed class AdamW(IEnumerable<Tensor> parameters, double lr, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8, double weightDecay = 0.01)
{
    readonly Tensor[] ps = [.. parameters];
    float[][]? m, v;
    int step;

    public void ZeroGrad()
    {
        foreach (var p in ps) p.Grad = null;
    }

    public void Step()
    {
        m ??= [.. ps.Select(p => new float[p.Length])];
        v ??= [.. ps.Select(p => new float[p.Length])];
        step++;
        float stepSize = (float)(lr / (1 - Math.Pow(beta1, step)));
        float bc2 = (float)Math.Sqrt(1 - Math.Pow(beta2, step));
        float decay = (float)(1 - lr * weightDecay), b1 = (float)beta1, b2 = (float)beta2, e = (float)eps;
        for (int k = 0; k < ps.Length; k++)
        {
            if (ps[k].Grad is not { } g) continue;
            float[] w = ps[k].Data, mk = m[k], vk = v[k];
            for (int i = 0; i < w.Length; i++)
            {
                w[i] *= decay;
                mk[i] = b1 * mk[i] + (1 - b1) * g[i];
                vk[i] = b2 * vk[i] + (1 - b2) * g[i] * g[i];
                w[i] -= stepSize * mk[i] / (MathF.Sqrt(vk[i]) / bc2 + e);
            }
        }
    }
}
