import numpy as np

def softmax(x: np.ndarray) -> np.ndarray:
    # 多样本版本的softmax
    if x.ndim == 2:
        x -= np.max(x, axis=1, keepdims=True)  # 减去最大值，增加数值稳定性（防溢出）

        # 计算分母
        exp_x = np.exp(x)
        row_sums = np.sum(exp_x, axis=1, keepdims=True)

        # 计算结果
        res = exp_x / row_sums
        return res

    x = x - np.max(x)  # 防溢出
    return np.exp(x) / np.sum(np.exp(x))
