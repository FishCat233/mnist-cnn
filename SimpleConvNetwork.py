import collections
import matplotlib.pyplot as plt
import pickle as pkl

from pigeonet.layers import *
from mnist import *
from PIL import Image


def normalize(x):
    # 一维正则化
    min_val = np.min(x)
    max_val = np.max(x)
    normalized_x = (x - min_val) / (max_val - min_val)
    return normalized_x


class SimpleConvNetwork:
    def __init__(self):
        # 神金网络的参数
        input_dim = (1, 28, 28)
        filter_num = 30
        filter_size = 3
        pad = 0
        stride = 1
        w_std = np.sqrt(2 / 784)

        self.layers = collections.OrderedDict()
        self.layers["Conv1"] = Convolution(np.random.randn(filter_num, input_dim[0], filter_size, filter_size) * w_std,
                                           np.zeros(filter_num), stride=stride, pad=pad)
        out_size = (
            int((input_dim[1] - filter_size + 2 * pad) / stride) + 1,  # H
            int((input_dim[2] - filter_size + 2 * pad) / stride) + 1  # W
        )
        self.layers["BatchNorm1"] = BatchNormalization(1, 0)
        self.layers["ReLU1"] = ReLU()
        self.layers["Pooling1"] = MaxPooling(pool_h=2, pool_w=2, stride=2)
        out_size = (
            int((out_size[0] - 2) / stride) + 1,
            int((out_size[1] - 2) / stride) + 1
        )
        w_std = np.sqrt(2 / 270)
        self.layers["Conv2"] = Convolution(np.random.randn(filter_num, filter_num, filter_size, filter_size) * w_std,
                                           np.zeros(filter_num), stride=stride, pad=pad)
        out_size = (
            int((out_size[0] - filter_size + 2 * pad) / stride) + 1,  # H
            int((out_size[1] - filter_size + 2 * pad) / stride) + 1  # W
        )
        self.layers["BatchNorm2"] = BatchNormalization(1, 0)
        out_size = out_size[0] * out_size[1]
        self.layers["Affine1"] = Affine(3630, 100)
        self.layers["BatchNorm3"] = BatchNormalization(1, 0)
        self.layers["ReLU3"] = ReLU()
        self.layers["Affine2"] = Affine(100, 50)
        self.layers["BatchNorm4"] = BatchNormalization(1, 0)
        self.layers["ReLU4"] = ReLU()
        self.layers["Affine3"] = Affine(50, 10)
        self.out_layer = SoftmaxWithLoss()

    def load_params(self, path="params.pkl"):
        with open(path, "rb") as f:
            params: dict[str, dict] = pkl.load(f)

        for name, param in params.items():
            layer = self.layers[name]
            if isinstance(layer, HasParams):
                layer.read_params(param)
            else:
                raise Exception

    def save_params(self, path="params.pkl"):
        params = {}
        for name, layer in self.layers.items():
            if isinstance(layer, HasParams):
                params[name] = layer.get_params()

        with open(path, "wb") as f:
            pkl.dump(params, f)

    def predict(self, x, show_plot=False):
        o = np.copy(x)
        if x.ndim <= 3:
            np.reshape(x, (1,) + x.shape)

        for layer in self.layers.values():
            if isinstance(layer, TrainFlagMode):
                x = layer.forward(x, train_flg=False)
            else:
                x = layer.forward(x)

        if show_plot:
            plt.title("Predict")
            plt.axis('on')
            plt.xlabel(f"Predict: {np.argmax(x)}")
            plt.imshow(np.reshape(o, (28, 28)))
            plt.show()

        return x

    def loss(self, x, t):
        for layer in self.layers.values():
            x = layer.forward(x)

        out = self.out_layer.forward(x, t)
        return out

    def _accuracy(self, x, t, batch_size=100):
        N = x.shape[0]
        batch_num = int(np.ceil(N / batch_size))
        accuracy_sum = 0

        for batch_no in range(batch_num):
            start_idx = batch_no * batch_size
            end_idx = min(start_idx + batch_size, N)
            x_batch = x[start_idx:end_idx]
            t_batch = t[start_idx:end_idx]

            y_batch = self.predict(x_batch)
            y_batch = np.argmax(y_batch, axis=1)
            t_batch = np.argmax(t_batch, axis=1)
            accuracy_sum += np.sum(y_batch == t_batch)

        accuracy = accuracy_sum / float(N)
        return accuracy

    def _gradient(self, dout=1):
        dx = self.out_layer.backward(dout)

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dx = layer.backward(dx)

        return dx

    def optimize(self, learning_rate=0.1, iters_num=60000, batch_size=100, save_final_params=True,
                 save_params_per_epoch=False, show_plot=False):
        # 加载训练集
        (X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, flatten=False, one_hot_label=True)

        train_acc_list = []
        test_acc_list = []
        loss_list = []

        train_size = X_train.shape[0]
        test_size = X_test.shape[0]
        batch_num = np.random.randint(0, train_size, batch_size * iters_num)
        iter_per_epoch = max(train_size / batch_size, 1)

        for i in range(iters_num):
            # mini-batch 抽样
            batch_mask = batch_num[i * batch_size:(i + 1) * batch_size]

            x_batch = X_train[batch_mask]
            t_batch = t_train[batch_mask]

            # 计算梯度
            loss_batch = self.loss(x_batch, t_batch)
            loss_list.append(loss_batch)
            self._gradient()

            # 更新参数
            for layer in self.layers.values():
                if isinstance(layer, HasParams):
                    layer.update_params(learning_rate)

            # for layer_name in ("Conv1", "Conv2", "Affine1", "Affine2", "Affine3"):
            #     self.layers[layer_name].w -= learning_rate * self.layers[layer_name].dw
            #     self.layers[layer_name].b -= learning_rate * self.layers[layer_name].db
            #
            # for layer_name in ("BatchNorm1", "BatchNorm2", "BatchNorm3", "BatchNorm4"):
            #     self.layers[layer_name].beta -= learning_rate * self.layers[layer_name].dbeta
            #     self.layers[layer_name].gamma -= learning_rate * self.layers[layer_name].dgamma

            # 记录过程
            if i % iter_per_epoch == 0:
                train_acc = self._accuracy(X_train, t_train)
                test_acc = self._accuracy(X_test, t_test)
                train_acc_list.append(train_acc)
                test_acc_list.append(test_acc)
                print(f"epoch {int(i / iter_per_epoch)} | train acc: {train_acc} | test acc: {test_acc}")

                if save_params_per_epoch:
                    # 保存当前epoch的参数
                    self.save_params(f"./params/{int(i / iter_per_epoch)}_tr{train_acc:.4f}_tt{test_acc:.4f}.pkl")

        if save_final_params:
            self.save_params()

        if show_plot:
            plt.title("Losing in Train!")

            plt.subplot(1, 2, 1)
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.ylim(0, 1.0)
            x = np.arange(len(train_acc_list))
            plt.plot(x, train_acc_list, label="train acc", linestyle='--')
            plt.plot(x, test_acc_list, label="test acc")
            plt.legend(loc="lower right")

            plt.subplot(1, 2, 2)
            plt.xlabel("Iter")
            plt.ylabel("Loss")
            plt.ylim(0, 10)
            plt.autoscale(enable=True, axis="y", tight=True)
            plt.plot(np.arange(len(loss_list)), loss_list)

            plt.show()


if __name__ == "__main__":
    network = SimpleConvNetwork()
    # network.load_params()

    network.optimize(iters_num=2400, save_final_params=True, save_params_per_epoch=True, show_plot=True)

    # (X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, flatten=False, one_hot_label=True)
    #
    # train_acc = network._accuracy(X_train, t_train, batch_size=100)
    # test_acc = network._accuracy(X_test, t_test, batch_size=100)
    # print(f"train acc: {train_acc} | test acc: {test_acc}")

    # network.save_params()
    # x = np.random.choice(X_test.shape[0], 1)
    # network.predict(X_test[x], True)

    img = Image.open("number.png")
    img = img.convert("L")
    x = np.array(img).flatten()
    x = normalize(x)
    x = np.abs(1 - x)
    x = np.reshape(x, (1, 1, 28, 28))
    network.predict(x, show_plot=True)

    # with open("network.pkl", "wb") as f:
    #     pkl.dump(network, f)
