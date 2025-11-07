import collections


class NeturalNetwork:
    def __init__(self):
        """
        初始化网络
        """
        self.layers = collections.OrderedDict()
        pass

    def add_layer(self, layer_name, layer):
        pass

    def set_out_layer(self, layer):
        self.out_layer = layer

    def load_params(self):
        pass

    def save_params(self):
        pass

    def predict(self):
        pass

    def loss(self):
        pass

    def accuracy(self):
        pass

    def gradient(self):
        pass

    def optimize(self):
        pass