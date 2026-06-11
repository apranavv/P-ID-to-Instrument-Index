import json
tags = json.loads(open('output/tags/reconstructed_tags.json', encoding='utf-8').read())
print(f"{'Tag':<15} {'Prefix':<8} {'Confidence'}")
print("-" * 35)
for t in tags:
    print(f"{t['tag']:<15} {t['prefix']:<8} {t['combined_confidence']}")
