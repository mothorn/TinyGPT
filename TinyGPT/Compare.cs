public static class Compare
{
    public static void Run(string inputPath, string outputPath)
    {
        using var r = new BinaryReader(File.OpenRead(inputPath));
        int vocabSize = r.ReadInt32(), batch = r.ReadInt32(), blockSize = r.ReadInt32(), time = r.ReadInt32();
        int nEmbd = r.ReadInt32(), nHead = r.ReadInt32(), nLayer = r.ReadInt32(), steps = r.ReadInt32();
        float lr = r.ReadSingle();
        var c = new Config(batch, blockSize, steps, 1, lr, 1, nEmbd, nHead, nLayer, 0f);

        int[,] ReadTokens()
        {
            var a = new int[batch, time];
            for (int b = 0; b < batch; b++)
                for (int t = 0; t < time; t++) a[b, t] = r.ReadInt32();
            return a;
        }
        var x = ReadTokens();
        var y = ReadTokens();

        var model = new GPTLanguageModel(c, vocabSize);
        var parameters = model.Parameters().ToArray();
        foreach (var p in parameters)
        {
            var shape = new int[r.ReadInt32()];
            for (int i = 0; i < shape.Length; i++) shape[i] = r.ReadInt32();
            if (!shape.SequenceEqual(p.Shape)) throw new InvalidDataException($"expected [{string.Join(",", p.Shape)}], got [{string.Join(",", shape)}]");
            for (int i = 0; i < p.Length; i++) p.Data[i] = r.ReadSingle();
        }

        using var w = new BinaryWriter(File.Create(outputPath));
        void Write(float[] values)
        {
            foreach (var value in values) w.Write(value);
        }
        var optimizer = new AdamW(parameters, lr);
        for (int step = 0; step < steps; step++)
        {
            var (logits, loss) = model.Forward(x, y);
            optimizer.ZeroGrad();
            loss!.Backward();
            w.Write(loss.Data[0]);
            if (step == 0)
            {
                Write(logits.Data);
                foreach (var p in parameters) Write(p.Grad!);
            }
            optimizer.Step();
        }
        foreach (var p in parameters) Write(p.Data);
    }
}
