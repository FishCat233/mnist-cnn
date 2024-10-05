from abc import ABC, abstractmethod

class AbstractLayer(ABC):
    """
    层 抽象类
    """
    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def backward(self, dout):
        pass

class HasParams(ABC):
    @abstractmethod
    def get_params(self) -> dict:
        pass

    @abstractmethod
    def read_params(self, params: dict):
        pass

    @abstractmethod
    def update_params(self, learning_rate):
        pass

class TrainFlagMode(ABC):
    @abstractmethod
    def forward(self, x, train_flg=True):
        pass