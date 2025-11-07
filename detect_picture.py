from locale import normalize

import numpy as np
from PIL import Image
from SimpleConvNetwork import SimpleConvNetwork
import pickle as pkl


def normalize(x):
    min_val = np.min(x)
    max_val = np.max(x)
    normalized_x = (x - min_val) / (max_val - min_val)
    return normalized_x


if __name__ == "__main__":
    # network = SimpleConvNetwork()
    # network.load_params("params.pkl")

    with open("network.pkl", "rb") as f:
        network = pkl.load(f)

    img = Image.open("number.png")
    img = img.convert("L")
    x = np.array(img).flatten()
    x = normalize(x)
    x = np.abs(1 - x)
    x = np.reshape(x, (1, 1, 28, 28))
    network.predict(x, show_plot=True)
