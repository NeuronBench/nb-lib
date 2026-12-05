"""Train a digit classifier made to be copied by realistic neurons, and
export it for demos/digits_transfer.ncl.

    uv run --with onnx --with numpy --with scikit-learn python -I models/make_digits_binary.py

Its 32 hidden units are binary: each is on when a weighted sum of the
pixels crosses a threshold, which is what a neuron with excitatory and
inhibitory synapses can do. A linear layer reads the digit from them.
Made in three steps: a tanh network learns the task; each hidden unit's
on/off pattern is refitted with a maximum-margin linear classifier (same
code, widest margins); logistic regression reads the digit from the code.

Writes models/digits_binary.onnx: pixels [1, 64] in [0, 1] ->
answer [1, 10] (nearly one-hot) and code [1, 32] (0 or 1).

The images of digit_stream.ncl's `test` stream are held out of all three
steps. Deterministic; rerun after editing and commit the output.
"""

import pathlib
import re

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

OUT = pathlib.Path(__file__).resolve().parent
HIDDEN = 32
# Steepness of the exported step (a clipped ramp) and of the answer's softmax.
STEP_GAIN = 1000.0
ANSWER_GAIN = 50.0


def stream(name):
    text = (OUT / "digit_stream.ncl").read_text()
    part = text.split(f"{name} = [")[1].split("],\n")[0]
    rows = re.findall(r"label = (\d+), predicted = \d+, pixels = \[([^\]]*)\]", part)
    return np.array([[float(v) for v in p.split(",")] for _, p in rows]), np.array([int(l) for l, _ in rows])


x_train, y_train = stream("train")
x_test, y_test = stream("test")
digits = load_digits()
x_all, y_all = digits.data / 16.0, digits.target
held = {tuple(np.round(r, 4)) for r in x_test}
keep = np.array([tuple(np.round(r, 4)) not in held for r in x_all])
x, y = x_all[keep], y_all[keep]

mlp = MLPClassifier(hidden_layer_sizes=(HIDDEN,), activation="tanh", alpha=1e-2, max_iter=3000, random_state=0).fit(x, y)
on = (x @ mlp.coefs_[0] + mlp.intercepts_[0]) > 0
w1 = np.zeros((64, HIDDEN))
b1 = np.zeros(HIDDEN)
for j in range(HIDDEN):
    svc = LinearSVC(C=3.0, max_iter=20000).fit(x, on[:, j])
    w1[:, j], b1[j] = svc.coef_[0], svc.intercept_[0]


def code(images):
    return ((images @ w1 + b1) > 0).astype(float)


readout = LogisticRegression(C=1.0, max_iter=5000).fit(code(x), y)
w2, b2 = readout.coef_.T, readout.intercept_
print(
    f"accuracy: fitted images {readout.score(code(x), y):.3f}, "
    f"stream train {readout.score(code(x_train), y_train):.3f}, stream test {readout.score(code(x_test), y_test):.3f}"
)
print(f"hidden units on: {code(x_train).mean():.2f} of the time")


def const(name, array, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(array, dtype), name)


nodes = [
    # Reshape to the 8x8 image and back, so the Models window draws the digit.
    helper.make_node("Reshape", ["pixels", "image_shape"], ["image"], name="image"),
    helper.make_node("Reshape", ["image", "flat_shape"], ["flat"], name="flat"),
    helper.make_node("Gemm", ["flat", "w1", "b1"], ["hidden_pre"], name="hidden_pre"),
    helper.make_node("Mul", ["hidden_pre", "step_gain"], ["hidden_steep"], name="hidden_steep"),
    helper.make_node("Add", ["hidden_steep", "half"], ["hidden_shifted"], name="hidden_shifted"),
    helper.make_node("Clip", ["hidden_shifted", "zero", "one"], ["code"], name="code"),
    helper.make_node("Gemm", ["code", "w2", "b2"], ["logits"], name="logits"),
    helper.make_node("Mul", ["logits", "answer_gain"], ["logits_steep"], name="logits_steep"),
    helper.make_node("Softmax", ["logits_steep"], ["answer"], name="answer", axis=1),
]
graph = helper.make_graph(
    nodes,
    "digits_binary",
    [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, 64])],
    [
        helper.make_tensor_value_info("answer", TensorProto.FLOAT, [1, 10]),
        helper.make_tensor_value_info("code", TensorProto.FLOAT, [1, HIDDEN]),
    ],
    initializer=[
        const("image_shape", [8, 8], np.int64),
        const("flat_shape", [1, 64], np.int64),
        const("w1", w1),
        const("b1", b1[None, :]),
        const("w2", w2),
        const("b2", b2[None, :]),
        const("step_gain", [[STEP_GAIN]]),
        const("half", [[0.5]]),
        const("zero", 0.0),
        const("one", 1.0),
        const("answer_gain", [[ANSWER_GAIN]]),
    ],
    doc_string="8x8 digit classifier with 32 binary hidden units: code = step(pixels W1 + b1), answer = one-hot of code W2 + b2.",
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT / "digits_binary.onnx")

# The exported graph must agree with the fitted pieces.
ref = ReferenceEvaluator(model)
agree = 0
for image, label in zip(x_test, y_test):
    answer, exported_code = ref.run(None, {"pixels": image[None, :].astype(np.float32)})
    assert np.abs(exported_code[0] - code(image[None, :])[0]).max() < 0.02 or np.abs(image @ w1 + b1).min() < 0.01
    agree += int(answer[0].argmax() == readout.predict(code(image[None, :]))[0])
assert agree >= len(x_test) - 1, agree
print("wrote digits_binary.onnx")
