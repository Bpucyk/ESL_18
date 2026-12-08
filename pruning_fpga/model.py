"""Train, prune and export the classifier. Map only its final linear layer to RTL."""

from copy import deepcopy
import gzip
import hashlib
from pathlib import Path
import struct
from urllib.request import urlopen
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune
from torch.utils.benchmark import Timer


IMAGE_PIXELS = 784
HIDDEN = 128
CLASSES = 10
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873b",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3d",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
MNIST_NPZ_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def mnist_file(directory, name):
    path = directory / name
    if path.is_file():
        content = path.read_bytes()
        if hashlib.md5(content).hexdigest() == MNIST_FILES[name]:
            return gzip.decompress(content)
    errors = []
    for mirror in MNIST_MIRRORS:
        try:
            with urlopen(mirror + name, timeout=15) as response:
                content = response.read()
            if hashlib.md5(content).hexdigest() != MNIST_FILES[name]:
                raise ValueError("unexpected checksum")
            path.write_bytes(content)
            return gzip.decompress(content)
        except (OSError, ValueError) as error:
            errors.append(str(error))
    raise RuntimeError(f"Cannot read MNIST file {name} in {directory}: {'; '.join(errors)}")


def load_mnist(directory):
    directory = Path(directory)
    if directory.suffix.lower() == ".npz":
        return load_mnist_npz(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def read_split(prefix, samples):
        images = mnist_file(directory, f"{prefix}-images-idx3-ubyte.gz")
        labels = mnist_file(directory, f"{prefix}-labels-idx1-ubyte.gz")
        if (struct.unpack_from(">IIII", images) != (2051, samples, 28, 28)
                or struct.unpack_from(">II", labels) != (2049, samples)
                or len(images) != 16 + samples * IMAGE_PIXELS
                or len(labels) != 8 + samples):
            raise ValueError(f"Invalid MNIST IDX data: {prefix}")
        x = torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8)
        y = torch.frombuffer(bytearray(labels[8:]), dtype=torch.uint8)
        return x.reshape(samples, IMAGE_PIXELS).to(torch.float32).div_(255), y.to(torch.long)

    return (*read_split("train", 60_000), *read_split("t10k", 10_000))


def load_mnist_npz(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MNIST_NPZ_SHA256:
            raise ValueError(f"Unexpected checksum for MNIST archive: {path}")
    splits = []
    with np.load(path, allow_pickle=False) as data:
        for name, samples in (("train", 60_000), ("test", 10_000)):
            x, y = data[f"x_{name}"], data[f"y_{name}"]
            if x.shape != (samples, 28, 28) or y.shape != (samples,):
                raise ValueError(f"Unexpected MNIST archive shape for split: {name}")
            splits.extend((torch.from_numpy(x).reshape(samples, IMAGE_PIXELS).float().div_(255),
                           torch.from_numpy(y).long()))
    return tuple(splits)


def new_model():
    return nn.Sequential(nn.Linear(IMAGE_PIXELS, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, CLASSES))


def train(model, x, y, epochs, lr, seed):
    parameters = tuple(model.parameters())
    moments = [torch.zeros_like(parameter) for parameter in parameters]
    squares = [torch.zeros_like(parameter) for parameter in parameters]
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    step = 0
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(x), generator=generator).split(256):
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[indices]), y[indices]).backward()
            step += 1
            magnitude = (1 - beta2**step)**0.5
            learning_rate = lr / (1 - beta1**step)
            with torch.no_grad():
                for parameter, moment, square in zip(parameters, moments, squares, strict=True):
                    gradient = parameter.grad
                    moment.lerp_(gradient, 1 - beta1)
                    square.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                    denominator = square.sqrt().div_(magnitude).add_(epsilon)
                    parameter.addcdiv_(moment, denominator, value=-learning_rate)
    model.eval()


def apply_pruning(baseline, amount, *, structured=False):
    model = deepcopy(baseline)
    hidden, output = model[0], model[2]
    weights = [(hidden, "weight"), (output, "weight")]
    if not structured:
        prune.global_unstructured(weights, pruning_method=prune.L1Unstructured, amount=amount)
        return model, weights

    prune.ln_structured(hidden, "weight", amount=amount, n=2, dim=0)
    kept = hidden.weight_mask[:, 0]
    prune.custom_from_mask(hidden, "bias", kept)
    prune.custom_from_mask(output, "weight", kept.unsqueeze(0).expand_as(output.weight))
    return model, [*weights, (hidden, "bias")]


def accuracy(scores, labels):
    return (scores.argmax(dim=1) == labels).float().mean().item() * 100


def save_weights(model, directory, sparse):
    """Persist PyTorch tensors with compact CSR indices and reload the artifact."""
    payload = {}
    for name, layer in (("hidden", model[0]), ("output", model[2])):
        weight = layer.weight.detach()
        entry = {"bias": layer.bias.detach()}
        if sparse:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state.*")
                csr = weight.to_sparse_csr()
            columns = torch.uint8 if weight.shape[1] <= 256 else torch.int16
            pointers = torch.int16 if csr.values().numel() <= 32767 else torch.int32
            entry.update(shape=tuple(weight.shape), values=csr.values(),
                         col=csr.col_indices().to(columns), row=csr.crow_indices().to(pointers))
        else:
            entry["weight"] = weight
        payload[name] = entry

    path = directory / "model.pt"
    with path.open("wb") as stream:
        torch.save(payload, stream)
    stored = torch.load(path, map_location="cpu", weights_only=True)
    tensor_bytes = sum(
        value.nbytes for entry in stored.values() for value in entry.values() if isinstance(value, torch.Tensor)
    )
    return stored, tensor_bytes, path.stat().st_size


def sparse_inference(payload):
    layers = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state.*")
        for entry in payload.values():
            weight = torch.sparse_csr_tensor(
                entry["row"].to(torch.int32), entry["col"].to(torch.int32),
                entry["values"], size=entry["shape"],
            )
            layers.append((weight, entry["bias"][:, None]))
    (first, first_bias), (second, second_bias) = layers

    def forward(x):
        hidden = (torch.sparse.mm(first, x.T) + first_bias).relu()
        return (torch.sparse.mm(second, hidden) + second_bias).T

    return forward


def benchmark(model, sparse_predict, x, min_seconds):
    timings = []
    for batch in (1, 128):
        sample = x[:batch]
        for name, predict in (("dense", model), ("csr", sparse_predict)):
            if predict is None:
                continue
            timer = Timer("predict(sample)", globals={"predict": predict, "sample": sample}, num_threads=1)
            median = timer.blocked_autorange(min_run_time=min_seconds).median
            timings.append({"batch": batch, "layout": name, "median_us": median * 1e6})
    return timings


def quantize_output(model, train_x, test_x):
    """Use symmetric per-tensor scales. The bias has the product of the scales."""
    train_hidden = model[:2](train_x)
    test_hidden = model[:2](test_x)
    weight = model[2].weight
    input_scale = max(train_hidden.abs().max().item() / 127, 1e-12)
    # Leave room in the INT32 accumulator.
    bias_floor = model[2].bias.abs().max().item() / (input_scale * 2**30)
    weight_scale = max(weight.abs().max().item() / 127, bias_floor, 1e-12)
    bias_scale = input_scale * weight_scale
    qweight = (weight / weight_scale).round().clamp(-127, 127).to(torch.int8)
    qinput = (test_hidden / input_scale).round().clamp(-127, 127).to(torch.int8)
    bias = (model[2].bias.to(torch.float64) / bias_scale).round()
    max_magnitude = 128 * qweight.to(torch.int64).abs().sum(dim=1) + bias.abs()
    if torch.any(max_magnitude > 2**31 - 1):
        raise ValueError("The quantized layer may overflow a signed 32-bit accumulator.")
    qbias = bias.to(torch.int32)
    integer_logits = qinput.to(torch.int32) @ qweight.to(torch.int32).T + qbias
    return qweight, qbias, qinput, integer_logits, input_scale, weight_scale
