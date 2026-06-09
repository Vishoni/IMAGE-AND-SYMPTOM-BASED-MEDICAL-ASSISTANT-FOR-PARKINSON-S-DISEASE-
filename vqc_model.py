'''import torch
import torch.nn as nn
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_machine_learning.neural_networks import SamplerQNN
from qiskit_machine_learning.connectors import TorchConnector

def parity(x):
    return bin(x).count("1") % 2

def build_qnn(n):
    x = ParameterVector("x", n)
    t = ParameterVector("t", n)

    qc = QuantumCircuit(n)
    for i in range(n):
        qc.ry(x[i], i)
        qc.ry(t[i], i)

    return SamplerQNN(
        circuit=qc,
        input_params=x,
        weight_params=t,
        interpret=parity,
        output_shape=2
    )

class QuantumBinaryClassifier(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.q = TorchConnector(build_qnn(n))
        self.fc = nn.Linear(2, 2)

    def forward(self, x):
        return self.fc(self.q(x))'''

import torch
import torch.nn as nn
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_machine_learning.neural_networks import SamplerQNN
from qiskit_machine_learning.connectors import TorchConnector

def parity(x):
    return bin(x).count("1") % 2

def build_qnn(n):
    x = ParameterVector("x", n)
    t = ParameterVector("t", n)

    qc = QuantumCircuit(n)
    for i in range(n):
        qc.ry(x[i], i)
        qc.ry(t[i], i)

    return SamplerQNN(
        circuit=qc,
        input_params=x,
        weight_params=t,
        interpret=parity,
        output_shape=2
    )

class QuantumBinaryClassifier(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.q = TorchConnector(build_qnn(n))
        self.fc = nn.Linear(2, 2)

    def forward(self, x):
        return self.fc(self.q(x))