#!/usr/bin/env python3
"""repo 一致性檢查。

CI 只檢查「這次改到的檔案」和「這次的 commit」，所以 main 上別人留下的問題
不會讓你的 PR 變紅。只檢查單一檔案自己的格式，不檢查「某張 issue 有沒有對應檔案」
這類跨人的狀態，避免一個人沒傳檔就擋住所有人。

用法：
  python3 tools/check_repo.py --range BASE HEAD  只檢查這段範圍改到的檔案與 commit（CI 用這個）
  python3 tools/check_repo.py --range "" HEAD    跟 main 比，推之前自己跑這個
  python3 tools/check_repo.py                    檢查整個 repo（維護者偶爾用）
  python3 tools/check_repo.py --pr-body          從標準輸入讀 PR 描述，檢查署名與表情符號（CI 和 merge.sh 用）
  python3 tools/check_repo.py --strip            從標準輸入讀文字，刪掉署名行後印出（自動清理 issue 留言用）
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {".md", ".py", ".sh", ".sbatch", ".yml", ".yaml", ".txt", ".json", ".toml"}
MAX_BYTES = 50 * 1024 * 1024
FORBIDDEN_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}
AGENTS_MAX_LINES = 150

# 表情符號，以及勾勾、叉叉、星號這類圖示符號。
# 用編碼值在執行時組出來，原始碼裡不出現符號本身，不然這支程式會檢查到自己
_RANGES = [(0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x2B50, 0x2B55), (0xFE0F, 0xFE0F)]
EMOJI = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in _RANGES) + "]")
# 本專案不需要任何 AI 聲明，所以把 AI 當成作者的寫法一律擋下。
# 只提到工具名稱不擋（例如「更新 CLAUDE.md」「改用 Gemini 審查」），要搭配署名的說法才算
_AI = (r"(?<![a-z])(ai|claude|anthropic|chatgpt|gpt-?\d\w*|openai|copilot|gemini|cursor|codex"
       r"|windsurf|devin|aider|llm)(?![a-z])")
ATTRIBUTION = re.compile("|".join([
    # 署名行：Co-Authored-By:、Signed-off-by:、Assisted-by: 這類 xxx-by: 開頭的行
    r"^\s*[a-z]+(-[a-z]+)*-by\s*:",
    # 英文：Generated with Claude Code、Made with Cursor、Written by Gemini
    rf"\b(generated|created|made|written|built|produced|authored|assisted|powered|coded)"
    rf"\s+(with|by|using|via|in|from)\b[^\n]{{0,40}}?{_AI}",
    r"(?<![a-z])ai[- ](generated|assisted|written)",
    # AI 工具的對話或產品連結
    r"claude\.ai/(code|chat|share)|claude\.com/claude-code|chatgpt\.com/(share|c)/"
    r"|chat\.openai\.com|gemini\.google\.com/(share|app)|g\.co/gemini|copilot\.microsoft\.com",
    # 中文：由 Claude 產生、使用 ChatGPT 生成、Copilot 協助撰寫
    rf"(由|用|使用|透過|藉由|借助)\s*{_AI}[^\n，。；：]{{0,15}}?(產生|生成|撰寫|寫成|寫的|完成|協助|輔助|代寫)",
    rf"{_AI}\s*(產生|生成|撰寫|協助|輔助|代寫)",
]), re.IGNORECASE | re.MULTILINE)
SUMMARY_HEADINGS = ("做了什麼", "結果", "代表什麼")

errors: list[str] = []
warnings: list[str] = []


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def tracked_files() -> list[Path]:
    return [ROOT / line for line in git("ls-files").splitlines() if line]


def resolve_base(base: str, head: str) -> str:
    # 新分支第一次 push 時沒有 before；rebase 後強制推送時 before 不在歷史裡。兩種都改用與 main 的分岔點
    if base and set(base) != {"0"}:
        try:
            git("merge-base", "--is-ancestor", base, head)
            return base
        except subprocess.CalledProcessError:
            pass
    for ref in ("origin/main", "main"):
        try:
            return git("merge-base", ref, head).strip()
        except subprocess.CalledProcessError:
            continue
    return git("rev-parse", f"{head}~1").strip()


def changed_files(base: str, head: str) -> list[Path]:
    out = git("diff", "--name-only", "--diff-filter=ACMR", base, head)
    return [ROOT / line for line in out.splitlines() if line]


def check_files(paths: list[Path]) -> None:
    rels = {p.relative_to(ROOT).as_posix() for p in paths}
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        if not path.exists():
            continue
        if path.stat().st_size > MAX_BYTES:
            errors.append(f"{rel}：超過 50 MB，大檔案放 GPU4 的 /work，repo 只寫路徑")
        if path.suffix in FORBIDDEN_SUFFIXES:
            errors.append(f"{rel}：模型權重類的檔案不進 repo")
        if "venv/" in rel or "/.venv/" in rel or rel.startswith(".venv/"):
            errors.append(f"{rel}：虛擬環境不進 repo")
        if path.suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            for n, line in enumerate(text.splitlines(), 1):
                if EMOJI.search(line):
                    errors.append(f"{rel}:{n}：有表情符號或圖示符號，請改成文字")
                    break

    agents = ROOT / "AGENTS.md"
    if "AGENTS.md" in rels and agents.exists():
        lines = len(agents.read_text(encoding="utf-8").splitlines())
        if lines > AGENTS_MAX_LINES:
            warnings.append(f"AGENTS.md 有 {lines} 行，超過 {AGENTS_MAX_LINES} 行。請刪減，不要拆成更多檔案")

    for rel in sorted(r for r in rels if re.fullmatch(r"experiments/[^/]+/run\.sbatch", r)):
        sbatch = ROOT / rel
        if not sbatch.exists():
            continue
        text = sbatch.read_text(encoding="utf-8")
        for flag, why in (
            ("--time", "沒設時間上限，別人的 job 會排不進去"),
            ("--mem", "沒設記憶體，會佔走整台 730 GB"),
            ("--gres=gpu:", "GPU4 的每個 job 都必須指定卡"),
        ):
            if not re.search(rf"^#SBATCH\s+{re.escape(flag)}", text, re.M):
                errors.append(f"{rel}：缺少 #SBATCH {flag}（{why}）")
        if "RESULT_DIR" not in text:
            errors.append(f"{rel}：輸出要寫到 $RESULT_DIR，runner 才收得到結果")
    exp_dirs = {r.rsplit("/", 1)[0] for r in rels if re.fullmatch(r"experiments/[^/]+/[^/]+", r)}
    for d in sorted(exp_dirs):
        if (ROOT / d / "run.sbatch").exists() and not (ROOT / d / "check.py").exists():
            errors.append(f"{d}：缺少 check.py（把「怎麼判斷跑成功」寫成程式，GPU4 跑完會執行，見 experiments/_template/check.py）")

    # 只看這次檢查範圍內的結果目錄
    result_dirs = {
        r.split("/")[1] for r in rels if r.startswith("results/") and r.count("/") >= 2
    }
    for name in sorted(result_dirs):
        summary_dir = ROOT / "results" / name
        rel = f"results/{name}"
        summary = summary_dir / "summary.md"
        if not summary.exists():
            errors.append(f"{rel}：缺少 summary.md")
            continue
        text = summary.read_text(encoding="utf-8")
        missing = [h for h in SUMMARY_HEADINGS if f"## {h}" not in text]
        if missing:
            errors.append(f"{rel}/summary.md：缺少小標 {'、'.join(missing)}")
        elif "（待補）" in text:
            errors.append(f"{rel}/summary.md：白話摘要還沒補完（還有「（待補）」）")


def check_commits(base: str, head: str) -> None:
    out = git("log", "--format=%H%x00%B%x01", f"{base}..{head}")
    for entry in out.split("\x01"):
        if "\x00" not in entry:
            continue
        sha, body = entry.strip().split("\x00", 1)
        if ATTRIBUTION.search(body):
            errors.append(f"commit {sha[:8]}：訊息裡有工具或協作者署名")
        if EMOJI.search(body):
            errors.append(f"commit {sha[:8]}：訊息裡有表情符號")


def check_pr_body(body: str) -> None:
    if ATTRIBUTION.search(body):
        errors.append("PR 描述裡有工具或協作者署名（例如 Generated by ...），請刪掉那一行")
    if EMOJI.search(body):
        errors.append("PR 描述裡有表情符號或圖示符號，請改成文字")


def strip_attribution(text: str) -> str:
    """刪掉有署名的行。署名前常有 --- 分隔線，刪完後留在結尾的分隔線和空行也一起刪。"""
    lines = [line for line in text.splitlines() if not ATTRIBUTION.search(line)]
    while lines and lines[-1].strip() in ("", "---", "***", "___"):
        lines.pop()
    return "\n".join(lines)


def main() -> int:
    # Windows 主控台預設不是 UTF-8，中文訊息會變亂碼
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) >= 2 and sys.argv[1] == "--strip":
        sys.stdin.reconfigure(encoding="utf-8")
        print(strip_attribution(sys.stdin.read()), end="")
        return 0
    if len(sys.argv) >= 2 and sys.argv[1] == "--pr-body":
        sys.stdin.reconfigure(encoding="utf-8")
        check_pr_body(sys.stdin.read())
    elif len(sys.argv) >= 2 and sys.argv[1] == "--range":
        head = sys.argv[3] if len(sys.argv) > 3 else "HEAD"
        base = resolve_base(sys.argv[2] if len(sys.argv) > 2 else "", head)
        check_files(changed_files(base, head))
        check_commits(base, head)
    else:
        check_files(tracked_files())
    for w in warnings:
        print(f"警告：{w}")
    for e in errors:
        print(f"錯誤：{e}")
    if errors:
        print(f"未通過：{len(errors)} 個錯誤")
        return 1
    print("通過")
    return 0


if __name__ == "__main__":
    sys.exit(main())
