import importlib.util

# chutes 的分析需要 duckdb、numpy、matplotlib，CI 沒裝。缺任何一個就跳過那個資料夾，裝齊的電腦照常測
collect_ignore = [] if all(importlib.util.find_spec(m) for m in ("duckdb", "numpy", "matplotlib")) else ["chutes"]
