import numpy as np

from pigeonet.layers.AbstractLayer import AbstractLayer, TrainFlagMode


class Dropout(AbstractLayer, TrainFlagMode):
    def __init__(self, dropout_ratio=0.5):
        self.dropout_ratio = dropout_ratio  # 丢失率
        self.mask = None

    def forward(self, x, train_flg=True):
        if train_flg:
            self.mask = np.random.rand(*x.shape) > self.dropout_ratio
            return x * self.mask
        
        return x * (1.0 - self.dropout_ratio)

    def backward(self, dout):
        return dout * self.mask
