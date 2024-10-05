import numpy as np

from pigeonet.functions.util import im2col, col2im
from pigeonet.layers import AbstractLayer, HasParams


class Convolution(AbstractLayer, HasParams):
    """
    卷积层
    """

    def __init__(self, w, b, stride=1, pad=0):
        self.w: np.ndarray = w
        self.b: np.ndarray = b
        self.stride = stride
        self.pad = pad
        self.x = None
        self.out = None
        self.col_x = None
        self.col_w = None
        self.dw = None
        self.db = None

    def forward(self, x):
        FN, C, FH, FW = self.w.shape  # 过滤器的参数
        N, C, H, W = x.shape  # x 的参数
        P = self.pad
        OH = int((H + 2 * P - FH) / self.stride) + 1
        OW = int((W + 2 * P - FW) / self.stride) + 1

        col_x = im2col(x, FH, FW, self.stride, self.pad)
        col_w = self.w.reshape(FN, -1).T
        out = col_x @ col_w + self.b
        out = out.reshape(N, OH, OW, -1).transpose(0, 3, 1, 2)

        self.x = x
        self.col_x = col_x
        self.col_w = col_w
        self.out = out

        return out

    def backward(self, dout: np.ndarray):
        # 自动升维度
        if dout.ndim <= 2:
            dout = dout.reshape(self.out.shape)
        FN, C, FH, FW = self.w.shape
        dout = dout.transpose(0, 1, 3, 2).reshape(-1, FN)
        dx = dout @ self.col_w.T
        dx = col2im(dx, self.x.shape, FH, FW, stride=self.stride, pad=self.pad)
        dw = self.col_x.T @ dout
        self.dw = dw.transpose(1, 0).reshape(FN, C, FH, FW)
        self.db = np.sum(dout, axis=0)
        return dx

    def get_params(self):
        params = {
            "w": self.w,
            "b": self.b
        }
        return params

    def read_params(self, params: dict):
        self.w = params["w"]
        self.b = params["b"]

    def update_params(self, learning_rate):
        self.w -= learning_rate * self.dw
        self.b -= learning_rate * self.db