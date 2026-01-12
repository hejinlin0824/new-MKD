# algorithms/__init__.py

from .server import FedSTARServer
from .client import FedSTARClient

__all__ = ['FedSTARServer', 'FedSTARClient']

if __name__ == "__main__":
    print("FedSTAR Algorithms package initialized.")