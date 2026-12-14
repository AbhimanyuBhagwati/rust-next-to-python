docs = ["plan", "salaries", "lawsuit", "menu"]
secret = {"salaries", "lawsuit"}
for d in docs:
    if d in secret:
        docs.remove(d)
print(docs)
