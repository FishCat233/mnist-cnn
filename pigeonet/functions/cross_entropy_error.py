import numpy as np

def cross_entropy_error(y: np.ndarray, t: np.ndarray):
    # batch 版本的交叉熵损失函数
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    batch_size = y.shape[0]
    loss = -np.sum(t * np.log(y + 1e-8)) / batch_size
    return loss

if __name__ == '__main__':
    a = cross_entropy_error(np.arange(10, 20), np.arange(10, 20))
    print(type(a))