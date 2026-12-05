using System.Numerics;

public sealed class Tensor(float[] data, int[] shape)
{
    public static bool GradEnabled = true;

    public readonly float[] Data = data;
    public readonly int[] Shape = shape;
    public float[]? Grad;
    public bool RequiresGrad;
    Tensor[] parents = [];
    Action? backward;

    public Tensor(params int[] shape) : this(new float[shape.Aggregate(1, (a, b) => a * b)], shape) { }

    public int Length => Data.Length;
    float[] G => Grad ??= new float[Data.Length];

    Tensor Track(Action back, params Tensor[] inputs)
    {
        if (GradEnabled && inputs.Any(t => t.RequiresGrad))
        {
            RequiresGrad = true;
            parents = inputs;
            backward = back;
        }
        return this;
    }

    public void Backward()
    {
        var order = new Stack<Tensor>();
        var seen = new HashSet<Tensor>();
        void Visit(Tensor t)
        {
            if (!seen.Add(t)) return;
            foreach (var p in t.parents) Visit(p);
            order.Push(t);
        }
        Visit(this);
        seen.Clear();
        G[0] = 1;
        while (order.TryPop(out var t))
        {
            if (t.backward is null) continue;
            t.backward();
            (t.Grad, t.parents, t.backward) = (null, [], null);
        }
    }

    public static Tensor operator +(Tensor a, Tensor b)
    {
        var o = new Tensor(a.Shape);
        int n = b.Length;
        for (int i = 0; i < a.Length; i++) o.Data[i] = a.Data[i] + b.Data[i % n];
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G, bg = b.G;
            for (int i = 0; i < g.Length; i++)
            {
                ag[i] += g[i];
                bg[i % n] += g[i];
            }
        }, a, b);
    }

    public static Tensor operator *(Tensor a, float s)
    {
        var o = new Tensor(a.Shape);
        for (int i = 0; i < a.Length; i++) o.Data[i] = a.Data[i] * s;
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G;
            for (int i = 0; i < g.Length; i++) ag[i] += g[i] * s;
        }, a);
    }

    public Tensor Lookup(int[] idx, params int[] shape)
    {
        var w = this;
        int c = Shape[1];
        var o = new Tensor([.. shape, c]);
        for (int i = 0; i < idx.Length; i++) Array.Copy(w.Data, idx[i] * c, o.Data, i * c, c);
        return o.Track(() =>
        {
            float[] g = o.G, wg = w.G;
            for (int i = 0; i < idx.Length; i++) Axpy(1, g.AsSpan(i * c, c), wg.AsSpan(idx[i] * c, c));
        }, w);
    }

    public Tensor Linear(Tensor w, Tensor? b)
    {
        var x = this;
        int nIn = w.Shape[1], nOut = w.Shape[0], rows = x.Length / nIn;
        var o = new Tensor([.. x.Shape[..^1], nOut]);
        Parallel.For(0, rows, r =>
        {
            var xr = x.Data.AsSpan(r * nIn, nIn);
            for (int j = 0; j < nOut; j++) o.Data[r * nOut + j] = Dot(xr, w.Data.AsSpan(j * nIn, nIn)) + (b?.Data[j] ?? 0);
        });
        return o.Track(() =>
        {
            float[] g = o.G, xg = x.G, wg = w.G;
            Parallel.For(0, rows, r =>
            {
                for (int j = 0; j < nOut; j++) Axpy(g[r * nOut + j], w.Data.AsSpan(j * nIn, nIn), xg.AsSpan(r * nIn, nIn));
            });
            Parallel.For(0, nOut, j =>
            {
                for (int r = 0; r < rows; r++) Axpy(g[r * nOut + j], x.Data.AsSpan(r * nIn, nIn), wg.AsSpan(j * nIn, nIn));
            });
            if (b is null) return;
            var bg = b.G;
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < nOut; j++) bg[j] += g[r * nOut + j];
        }, b is null ? [x, w] : [x, w, b]);
    }

    public Tensor Transpose()
    {
        var a = this;
        int m = Shape[^2], n = Shape[^1], batches = Length / (m * n);
        var o = new Tensor([.. Shape[..^2], n, m]);
        for (int b = 0; b < batches; b++)
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++) o.Data[b * m * n + j * m + i] = a.Data[b * m * n + i * n + j];
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G;
            for (int b = 0; b < batches; b++)
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++) ag[b * m * n + i * n + j] += g[b * m * n + j * m + i];
        }, a);
    }

    public Tensor MatMul(Tensor other)
    {
        var (a, c) = (this, other);
        int m = a.Shape[^2], k = a.Shape[^1], n = c.Shape[^1], batches = a.Length / (m * k);
        var o = new Tensor([.. a.Shape[..^1], n]);
        Parallel.For(0, batches * m, row =>
        {
            int b = row / m;
            var orow = o.Data.AsSpan(row * n, n);
            for (int p = 0; p < k; p++) Axpy(a.Data[row * k + p], c.Data.AsSpan((b * k + p) * n, n), orow);
        });
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G, cg = c.G;
            Parallel.For(0, batches * m, row =>
            {
                int b = row / m;
                var grow = g.AsSpan(row * n, n);
                for (int p = 0; p < k; p++) ag[row * k + p] += Dot(grow, c.Data.AsSpan((b * k + p) * n, n));
            });
            Parallel.For(0, batches * k, crow =>
            {
                int b = crow / k, p = crow % k;
                for (int i = 0; i < m; i++) Axpy(a.Data[(b * m + i) * k + p], g.AsSpan((b * m + i) * n, n), cg.AsSpan(crow * n, n));
            });
        }, a, c);
    }

    public Tensor MaskedFill(Tensor mask, float value)
    {
        var a = this;
        int t = Shape[^1], size = mask.Shape[^1];
        var o = new Tensor(Shape);
        bool Keep(int i) => mask.Data[i / t % t * size + i % t] != 0;
        for (int i = 0; i < Length; i++) o.Data[i] = Keep(i) ? a.Data[i] : value;
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G;
            for (int i = 0; i < g.Length; i++)
                if (Keep(i)) ag[i] += g[i];
        }, a);
    }

    public Tensor Softmax()
    {
        var a = this;
        int n = Shape[^1];
        var o = new Tensor(Shape);
        Parallel.For(0, Length / n, r =>
        {
            var x = a.Data.AsSpan(r * n, n);
            var y = o.Data.AsSpan(r * n, n);
            float max = float.NegativeInfinity, sum = 0;
            foreach (var v in x) max = MathF.Max(max, v);
            for (int j = 0; j < n; j++) sum += y[j] = MathF.Exp(x[j] - max);
            for (int j = 0; j < n; j++) y[j] /= sum;
        });
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G;
            Parallel.For(0, Length / n, r =>
            {
                var y = o.Data.AsSpan(r * n, n);
                var gr = g.AsSpan(r * n, n);
                float dot = Dot(y, gr);
                for (int j = 0; j < n; j++) ag[r * n + j] += y[j] * (gr[j] - dot);
            });
        }, a);
    }

    public static Tensor Cat(Tensor[] parts)
    {
        int rows = parts[0].Length / parts[0].Shape[^1], width = parts.Sum(p => p.Shape[^1]);
        var o = new Tensor([.. parts[0].Shape[..^1], width]);
        for (int r = 0, off = 0; r < rows; r++)
            foreach (var p in parts)
            {
                int n = p.Shape[^1];
                Array.Copy(p.Data, r * n, o.Data, off, n);
                off += n;
            }
        return o.Track(() =>
        {
            var g = o.G;
            for (int r = 0, off = 0; r < rows; r++)
                foreach (var p in parts)
                {
                    int n = p.Shape[^1];
                    Axpy(1, g.AsSpan(off, n), p.G.AsSpan(r * n, n));
                    off += n;
                }
        }, parts);
    }

    public Tensor Relu()
    {
        var a = this;
        var o = new Tensor(Shape);
        for (int i = 0; i < Length; i++) o.Data[i] = MathF.Max(a.Data[i], 0);
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G;
            for (int i = 0; i < g.Length; i++)
                if (a.Data[i] > 0) ag[i] += g[i];
        }, a);
    }

    public Tensor Dropout(float p, Random rng)
    {
        var a = this;
        var mask = new float[Length];
        for (int i = 0; i < Length; i++) mask[i] = rng.NextSingle() < p ? 0 : 1 / (1 - p);
        var o = new Tensor(Shape);
        for (int i = 0; i < Length; i++) o.Data[i] = a.Data[i] * mask[i];
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G;
            for (int i = 0; i < g.Length; i++) ag[i] += g[i] * mask[i];
        }, a);
    }

    public Tensor LayerNorm(Tensor w, Tensor b, float eps = 1e-5f)
    {
        var a = this;
        int n = Shape[^1], rows = Length / n;
        var o = new Tensor(Shape);
        var xhat = new float[Length];
        var rstd = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            var x = a.Data.AsSpan(r * n, n);
            float mean = 0, variance = 0;
            foreach (var v in x) mean += v;
            mean /= n;
            foreach (var v in x) variance += (v - mean) * (v - mean);
            rstd[r] = 1 / MathF.Sqrt(variance / n + eps);
            for (int j = 0; j < n; j++)
            {
                xhat[r * n + j] = (x[j] - mean) * rstd[r];
                o.Data[r * n + j] = xhat[r * n + j] * w.Data[j] + b.Data[j];
            }
        }
        return o.Track(() =>
        {
            float[] g = o.G, ag = a.G, wg = w.G, bg = b.G;
            for (int r = 0; r < rows; r++)
            {
                float meanD = 0, meanDx = 0;
                for (int j = 0; j < n; j++)
                {
                    int i = r * n + j;
                    float d = g[i] * w.Data[j];
                    meanD += d;
                    meanDx += d * xhat[i];
                    wg[j] += g[i] * xhat[i];
                    bg[j] += g[i];
                }
                meanD /= n;
                meanDx /= n;
                for (int j = 0; j < n; j++)
                {
                    int i = r * n + j;
                    ag[i] += rstd[r] * (g[i] * w.Data[j] - meanD - xhat[i] * meanDx);
                }
            }
        }, a, w, b);
    }

    public Tensor CrossEntropy(int[] targets)
    {
        var a = this;
        int n = Shape[^1], rows = targets.Length;
        var probs = new float[Length];
        double loss = 0;
        for (int r = 0; r < rows; r++)
        {
            var x = a.Data.AsSpan(r * n, n);
            var p = probs.AsSpan(r * n, n);
            float max = float.NegativeInfinity, sum = 0;
            foreach (var v in x) max = MathF.Max(max, v);
            for (int j = 0; j < n; j++) sum += p[j] = MathF.Exp(x[j] - max);
            for (int j = 0; j < n; j++) p[j] /= sum;
            loss -= x[targets[r]] - max - MathF.Log(sum);
        }
        var o = new Tensor([(float)(loss / rows)], []);
        return o.Track(() =>
        {
            var ag = a.G;
            float scale = o.G[0] / rows;
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < n; j++) ag[r * n + j] += scale * (probs[r * n + j] - (j == targets[r] ? 1 : 0));
        }, a);
    }

    static float Dot(ReadOnlySpan<float> x, ReadOnlySpan<float> y)
    {
        int w = Vector<float>.Count, i = 0;
        var acc = Vector<float>.Zero;
        for (; i <= x.Length - w; i += w) acc += new Vector<float>(x[i..]) * new Vector<float>(y[i..]);
        float s = Vector.Sum(acc);
        for (; i < x.Length; i++) s += x[i] * y[i];
        return s;
    }

    static void Axpy(float alpha, ReadOnlySpan<float> x, Span<float> y)
    {
        int w = Vector<float>.Count, i = 0;
        for (; i <= x.Length - w; i += w) (new Vector<float>(y[i..]) + alpha * new Vector<float>(x[i..])).CopyTo(y[i..]);
        for (; i < x.Length; i++) y[i] += alpha * x[i];
    }
}
