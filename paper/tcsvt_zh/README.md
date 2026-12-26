# 论文中文译本（作者内部阅读用）

对应英文投稿版 `paper/tcsvt/`（2026-12-26，提交 00ea533）。英文版是投稿和审稿依据；两者不一致时以英文版为准。

## 编译

需要 XeLaTeX 和 ctex 宏包（本机 CTeX/MiKTeX 已有），字体为 Windows 自带的宋体/黑体和 Times New Roman：

```
xelatex main_zh && bibtex main_zh && xelatex main_zh && xelatex main_zh
```

图片直接引用 `paper/figs/`，与英文版完全相同（图中文字仍为英文）。

## 与英文版的对应

- `main_zh.tex`：标题、作者单位、基金、摘要、关键词已译；`sec1`–`sec5` 逐节翻译。
- 数字、公式、表格数值、引用、交叉引用均与英文版一致（逐文件自动比对过）。仅有两类有意改写：
  表中的 “1-f” 写成“单帧”，预印本日期 “August and November 2026” 写成“2026 年 8 月和 11 月”。
- 术语见 `glossary_zh.md`。方法名、数据集名、模型名保留英文。
- 参考文献保留英文原文。
- 去掉了 IEEE 模板的首字下沉（中文在 XeLaTeX 下无法使用）。

英文版修改后，中文版不会自动更新，需要重新翻译改动的段落。
