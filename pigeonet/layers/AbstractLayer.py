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