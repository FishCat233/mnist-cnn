import numpy as np


class Affine:
    """
    全连接层
    """

    def __init__(self, input_num, output_num):
        self.input_num = input_num
        self.output_num = output_num

        self.w = np.random.randn(input_num, output_num) * (np.sqrt(2 / input_num))
        self.b = np.zeros(output_num, )
        self.x = None
        self.dw = None
        self.db = None

    def forward(self, x: np.ndarray):
        if x.ndim > 2:
            # 高维度 x 展平
            N = x.shape[0]
            x = x.reshape(N, -1)
        self.x = x
        out = self.x @ self.w + self.b
        return out

    def backward(self, dout):
        dx = dout @ self.w.T
        self.dw = self.x.T @ dout
        self.db = np.sum(dout, axis=0)
        return dx

    def get_params(self):
        params = {
            "w": self.w,
            "b": self.b
        }
        return params