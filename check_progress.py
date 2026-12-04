import os, re, sys

T = os.environ.get("TINYGPT_DIR", os.path.expanduser("~/Source/hyperal/TinyGPT"))
G = os.environ.get("TINYGPT_GUIDE", os.path.join(T, "GUIDE.md"))


def src(name):
    p = os.path.join(T, "Classes", name + ".cs")
    if not os.path.exists(p):
        return ""
    s = open(p, encoding="utf-8-sig").read()
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def checks():
    m, h, mh, ff, b = (src(n) for n in ("BigramModel", "Head", "MultiHeadAttention", "FeedForward", "Block"))
    allc = m + h + mh + ff + b
    pp = os.path.join(T, "Program.cs")
    prog = open(pp, encoding="utf-8-sig").read() if os.path.exists(pp) else ""
    prog = re.sub(r"//[^\n]*", "", prog)
    prog = "".join(l for l in prog.splitlines(True) if "new BigramModel" in l)
    return {
        12: "Linear(" in m,
        13: m.count("Embedding(") >= 2,
        14: "softmax" in h and "transpose" in h,
        15: "ModuleList" in mh,
        16: "ReLU" in ff,
        17: "class Block" in b and "Block(" in m.replace("class BigramModel", ""),
        18: bool(re.search(r"=\s*\w+\s*\+\s*\w+\.forward", b)) and "4 *" in ff,
        19: "LayerNorm" in b,
        20: "Dropout" in allc and "dropout" in ff and "nLayer" in prog,
    }


def main():
    c = checks()
    here = 12
    while here <= 20 and c[here]:
        here += 1
    g = open(G, encoding="utf-8").read()
    titles = dict(re.findall(r"^\| (\d+) \| \[([^\]]+)\]\(#step-\d+\)", g, flags=re.M))

    def row(mo):
        n = int(mo.group(2))
        mark = "✅" if n < here else ("👉" if n == here else "")
        return mo.group(1) + (" " + mark + " |" if mark else " |")

    new = re.sub(r"^(\| (\d+) \| \[[^\]]+\]\(#step-\d+\) \| [^|]+\|)[^|\n]*\|$", row, g, flags=re.M)
    if here <= 20:
        top = f"**You're here → [Step {here}: {titles[str(here)].lower()}](#step-{here})**"
    else:
        top = "**All 20 steps done → tell Claude, the Luau test is next**"
    new = re.sub(r"^\*\*(You're here|All 20 steps done)[^\n]*?\*\*", top, new, count=1, flags=re.M)
    if new != g:
        open(G, "w", encoding="utf-8").write(new)
    print("step", here, "changed" if new != g else "same")


if __name__ == "__main__":
    sys.exit(main())
