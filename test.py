import pickle as pkl

with open("params.pkl", "rb") as f:
    params = pkl.load(f)

print(params)