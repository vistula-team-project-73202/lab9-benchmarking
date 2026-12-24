"""Train the Fashion-MNIST CNN, save it, and export it to ONNX."""
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import CNN, MODELS, SEED, THREADS, dataset, set_seed

EPOCHS = 3


def train():
    set_seed()
    torch.set_num_threads(THREADS)
    loader = DataLoader(dataset(train=True), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    model = CNN().train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(EPOCHS):
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        print(f"epoch {epoch + 1}/{EPOCHS} done, last batch loss {loss.item():.3f}")
    return model.eval()


def accuracy(model):
    loader = DataLoader(dataset(train=False), batch_size=256)
    with torch.inference_mode():
        correct = sum((model(x).argmax(1) == y).sum().item() for x, y in loader)
    return correct / len(loader.dataset)


if __name__ == "__main__":
    model = train()
    print(f"test accuracy: {accuracy(model):.4f}")
    torch.save(model.state_dict(), MODELS / "cnn.pt")
    torch.onnx.export(model, (torch.zeros(1, 1, 28, 28),), MODELS / "cnn.onnx",
                      input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, dynamo=False)
    print("saved models/cnn.pt and models/cnn.onnx")
