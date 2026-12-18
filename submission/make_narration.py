from content import SLIDES
n = sum(len(s["narr"].split()) for s in SLIDES)
with open("narration.md", "w", encoding="utf8") as f:
    f.write(f"# Narration script ({n} words, about 6 minutes)\n\n")
    for i, s in enumerate(SLIDES):
        f.write(f"## Slide {i + 1}: {s['title']}\n\n{s['narr']}\n\n")
