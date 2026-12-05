public sealed class Head(Config c, int headSize) : Module
{
    readonly Linear key = new(c.NEmbd, headSize, bias: false);
    readonly Linear query = new(c.NEmbd, headSize, bias: false);
    readonly Linear value = new(c.NEmbd, headSize, bias: false);
    readonly Tensor tril = new([.. Enumerable.Range(0, c.BlockSize * c.BlockSize).Select(i => i % c.BlockSize <= i / c.BlockSize ? 1f : 0f)], [c.BlockSize, c.BlockSize]);
    readonly Dropout dropout = new(c.Dropout);

    public Tensor Forward(Tensor x)
    {
        var k = key.Forward(x);
        var q = query.Forward(x);
        var wei = q.MatMul(k.Transpose()) * MathF.Pow(headSize, -0.5f);
        wei = wei.MaskedFill(tril, float.NegativeInfinity);
        wei = wei.Softmax();
        wei = dropout.Forward(wei);
        var v = value.Forward(x);
        return wei.MatMul(v);
    }

    public override IEnumerable<Tensor> Parameters() => [.. key.Parameters(), .. query.Parameters(), .. value.Parameters()];
}

public sealed class MultiHeadAttention(Config c, int numHeads, int headSize) : Module
{
    readonly Head[] heads = [.. Enumerable.Range(0, numHeads).Select(_ => new Head(c, headSize))];
    readonly Linear proj = new(headSize * numHeads, c.NEmbd);
    readonly Dropout dropout = new(c.Dropout);

    public Tensor Forward(Tensor x)
    {
        var o = Tensor.Cat([.. heads.Select(h => h.Forward(x))]);
        return dropout.Forward(proj.Forward(o));
    }

    public override IEnumerable<Tensor> Parameters() => [.. heads.SelectMany(h => h.Parameters()), .. proj.Parameters()];
}

public sealed class FeedForward(Config c) : Module
{
    readonly Linear up = new(c.NEmbd, 4 * c.NEmbd);
    readonly Linear down = new(4 * c.NEmbd, c.NEmbd);
    readonly Dropout dropout = new(c.Dropout);

    public Tensor Forward(Tensor x) => dropout.Forward(down.Forward(up.Forward(x).Relu()));
    public override IEnumerable<Tensor> Parameters() => [.. up.Parameters(), .. down.Parameters()];
}

public sealed class Block(Config c) : Module
{
    readonly MultiHeadAttention sa = new(c, c.NHead, c.NEmbd / c.NHead);
    readonly FeedForward ffwd = new(c);
    readonly LayerNorm ln1 = new(c.NEmbd);
    readonly LayerNorm ln2 = new(c.NEmbd);

    public Tensor Forward(Tensor x)
    {
        x = x + sa.Forward(ln1.Forward(x));
        x = x + ffwd.Forward(ln2.Forward(x));
        return x;
    }

    public override IEnumerable<Tensor> Parameters() => [.. sa.Parameters(), .. ffwd.Parameters(), .. ln1.Parameters(), .. ln2.Parameters()];
}

public sealed class GPTLanguageModel(Config c, int vocabSize) : Module
{
    readonly Embedding tokenEmbeddingTable = new(vocabSize, c.NEmbd);
    readonly Embedding positionEmbeddingTable = new(c.BlockSize, c.NEmbd);
    readonly Block[] blocks = [.. Enumerable.Range(0, c.NLayer).Select(_ => new Block(c))];
    readonly LayerNorm lnF = new(c.NEmbd);
    readonly Linear lmHead = new(c.NEmbd, vocabSize);

    public (Tensor Logits, Tensor? Loss) Forward(int[,] idx, int[,]? targets = null)
    {
        int b = idx.GetLength(0), t = idx.GetLength(1);
        var tokEmb = tokenEmbeddingTable.Forward([.. idx.Cast<int>()], b, t);
        var posEmb = positionEmbeddingTable.Forward([.. Enumerable.Range(0, t)], t);
        var x = tokEmb + posEmb;
        foreach (var block in blocks) x = block.Forward(x);
        x = lnF.Forward(x);
        var logits = lmHead.Forward(x);
        return (logits, targets is null ? null : logits.CrossEntropy([.. targets.Cast<int>()]));
    }

    public int[,] Generate(int[,] idx, int maxNewTokens)
    {
        int b = idx.GetLength(0);
        for (int n = 0; n < maxNewTokens; n++)
        {
            int t = idx.GetLength(1), crop = Math.Min(t, c.BlockSize);
            var idxCond = new int[b, crop];
            for (int i = 0; i < b; i++)
                for (int j = 0; j < crop; j++) idxCond[i, j] = idx[i, t - crop + j];
            var (logits, _) = Forward(idxCond);
            var next = new int[b, t + 1];
            for (int i = 0; i < b; i++)
            {
                var probs = new Tensor(logits.Data[((i * crop + crop - 1) * vocabSize)..((i * crop + crop) * vocabSize)], [vocabSize]).Softmax();
                for (int j = 0; j < t; j++) next[i, j] = idx[i, j];
                next[i, t] = Multinomial(probs.Data);
            }
            idx = next;
        }
        return idx;
    }

    static int Multinomial(float[] probs)
    {
        float r = Rng.NextSingle();
        for (int i = 0; i < probs.Length; i++)
            if ((r -= probs[i]) < 0) return i;
        return probs.Length - 1;
    }

    public override IEnumerable<Tensor> Parameters() =>
        [.. tokenEmbeddingTable.Parameters(), .. positionEmbeddingTable.Parameters(), .. blocks.SelectMany(b => b.Parameters()), .. lnF.Parameters(), .. lmHead.Parameters()];
}
