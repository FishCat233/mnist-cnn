import numpy as np

class BatchNorm:
    def __init__(self, gamma=1, beta=0):
        self.gamma = gamma
        self.beta = beta
        self.x_hat = None

    def forward(self, x: np.ndarray):
        m = x.shape[0]
        mu = np.sum(x) / m
        sigma_square = np.sum(np.square(x - mu)) / m
        x_hat = (x - mu) / (np.sqrt(sigma_square + 10e-7))
        self.x_hat = x_hat
        y = self.gamma * x_hat + self.beta
        return y

    def backward(self, dout: np.ndarray):
        # TODO: 该死，我数学不好，推不出来，怎么办？！
        #  交给你了，未来的我！ =w=
        self.dbeta = np.sum(dout, axis=0)
