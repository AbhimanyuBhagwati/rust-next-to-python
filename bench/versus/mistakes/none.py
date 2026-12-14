rules = {"menu": "open", "salaries": "closed"}
def can_read(doc):
    return rules.get(doc) != "closed"
print(can_read("lawsuit"))   # nobody wrote a rule
