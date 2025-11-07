import numpy as np

from pigeonet.functions.util import im2col, col2im
from pigeonet.layers import AbstractLayer


class MaxPooling(AbstractLayer):
    """
    Max池化层
    """

    def __init__(self, pool_h, pool_w, stride=1, pad=0):
        self.pool_h: np.ndarray = pool_h
        self.pool_w: np.ndarray = pool_w
        self.stride = stride
        self.pad = pad
        self.x = None
        self.arg_max = None

    def forward(self, x):
        # 展开，计算，还原
        self.x = x
        N, C, H, W = x.shape
        OH = 1 + int((H - self.pool_h) / self.stride)
        OW = 1 + int((W - self.pool_w) / self.stride)

        col_x = im2col(x, self.pool_h, self.pool_w, self.stride, self.pad)
        col_x = col_x.reshape(-1, self.pool_h * self.pool_w)  # 通道展开

        self.arg_max = np.argmax(col_x, axis=1)
        out: np.ndarray = np.max(col_x, axis=1)
        out = out.reshape(N, OH, OW, C).transpose(0, 3, 1, 2)

        return out

    def backward(self, dout: np.ndarray):
        dout = dout.transpose(0, 2, 3, 1)

        # 将dout的值反向传播：除了最大值以外对应位置反向传播的值都是0
        # dout.size -> out最大值数量     pool_size -> 每一片池化区域的元素数量
        pool_size = self.pool_h * self.pool_w

        # 用了numpy的 advanced index
        dmax = np.zeros((dout.size, pool_size))
        dmax[np.arange(self.arg_max.size), self.arg_max.flatten()] = dout.flatten()  # 这句话太magic了，反复看

        dmax = dmax.reshape(dout.shape + (pool_size,))  # 真就变魔法?
        dcol_x = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1)
        dx = col2im(dcol_x, self.x.shape, self.pool_h, self.pool_w, self.stride, self.pad)

        return dx
