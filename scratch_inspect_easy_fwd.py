import json
import numpy as np

chrom = json.load(open('results/easy_forward_4exc_optimized.json'))
n = 49
deps = np.array(chrom[:n-1])
tofs = np.array(chrom[n-1:2*(n-1)])
seq = [int(x) for x in chrom[2*(n-1):]]

print("EASY FORWARD 4EXC:")
print(f"Finish time: {deps[-1] + tofs[-1]:.4f} days")
