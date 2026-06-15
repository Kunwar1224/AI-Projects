from recommender import train_or_load

r = train_or_load()
print()
print("TESTING:")
print()
recs = r.get_recommendations("Avatar")
print("Recommendations for Avatar:")
for m in recs[:5]:
    print(f"  - {m['title']} ({m['score']}%)")

print()
recs2 = r.get_recommendations("Batman")
print("Recommendations for Batman:")
for m in recs2[:5]:
    print(f"  - {m['title']} ({m['score']}%)")
