import torch

from src.network import CorrectionNetwork
from src.training_data import descriptor_mean_std, load_set

torch.manual_seed(0)

data = load_set("train", limit=10)
mean, std = descriptor_mean_std(data)

network = CorrectionNetwork(mean, std)
optimizer = torch.optim.Adam(network.parameters(), lr=0.001)

for step in range(2001):
    prediction = network(data.descriptors, data.signs)
    loss = ((prediction - data.target) ** 2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        print(f"step {step:5d}   RMSE {loss.sqrt().item():.5f} kcal/mol")
