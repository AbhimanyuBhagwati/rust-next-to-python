style = {"bold": False}
stack = []
stack.append(style)      # <b> opens: remember the old style
style["bold"] = True
style = stack.pop()      # </b> closes: go back
print(style)
