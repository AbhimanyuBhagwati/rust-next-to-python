import numpy as np
a = np.full(384, 100, dtype=np.int8)
print(a @ a, "instead of", 384 * 100 * 100)
