"""Make models/twin_fit.onnx: infer a Hodgkin-Huxley cell's Na and K
conductance scales from its voltage (simulation-based inference).

    uv run --with numpy --with onnx --with onnxruntime --with scikit-learn python -I models/make_twin_fit.py

The cell is demos/twin_fit.ncl's: one compartment, giant-squid Na, K and
leak channels, driven by a 0-40 uA/cm2 ramp in the first 40 ms of every
50 ms. A batched copy of nb-sim's CPU kernel (below) simulates 800 such
cells with random scales in 0.5..1.5, and an MLP learns to read the scales
back from features the model computes itself as it runs: running averages
(250 ms) of how much of the time the voltage sits above each of 16 levels,
and of its line length. The ONNX graph holds both the features (their state
comes back through Feedback inputs) and the MLP, so a scene only binds the
voltage. At the end the exported model is stepped run by run on new cells,
as nb-sim runs it.

Deterministic; rerun after editing and commit the output.
"""
import pathlib
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from sklearn.neural_network import MLPRegressor

OUT = pathlib.Path(__file__).resolve().parent / "twin_fit.onnx"

# --- A batched copy of nb-sim's CPU kernel (src/cpu_sim/mod.rs) for this
# cell: channels from the voltage, then the voltage from channel and input
# current, then the gates from the new voltage. Input current (bias +
# stimulator) is evaluated once per frame of 50 steps, as nb-sim does.
RTF = 8.314 * 310 / 96485.3 * 1000
E_K = RTF * np.log(5 / 140)
E_NA = RTF * np.log(145 / 5)
E_CL = -RTF * np.log(110 / 4)
DT = 1e-5
STEPS_PER_FRAME = 50
BIAS = -1.8
G_NA, G_K, G_L, C = 0.12, 0.036, 0.3e-3, 1e-6


def ss(v, vh, slope):
    return 1 / (1 + np.exp((vh - v) / slope))


def gauss_tau(v, vmax, base, amp, sigma):
    return base + amp * np.exp(-((vmax - v) ** 2) / sigma**2)


GATES = {
    "n": dict(vh=-53.0, slope=15.0, tau=(-79.0, 1.1e-3, 4.7e-3, 50.0)),
    "m": dict(vh=-40.0, slope=15.0, tau=(-38.0, 0.04e-3, 0.46e-3, 30.0)),
    "h": dict(vh=-62.0, slope=-7.0, tau=(-67.0, 1.2e-3, 7.4e-3, 20.0)),
}


def stimulus(t, p):
    """A LinearRamp stimulator: within [onset, offset) of each period the
    current ramps from start to end; otherwise `off`."""
    cyc = np.mod(t, p["period"])
    frac = (cyc - p["onset"]) / (p["offset"] - p["onset"])
    inside = (frac >= 0) & (frac <= 1)
    return np.where(inside, p["start"] + frac * (p["end"] - p["start"]), p["off"])


def simulate(s_na, s_k, stim, seconds, on_frame=None, v0=-88.0):
    """s_na, s_k: arrays of conductance scales. Calls on_frame(t, v) at the
    start of every frame (what a model running each frame would read)."""
    s_na = np.asarray(s_na, float); s_k = np.asarray(s_k, float)
    v = np.full(s_na.shape, v0)
    g = {k: np.full(s_na.shape, ss(v0, d["vh"], d["slope"])) for k, d in GATES.items()}
    frames = int(round(seconds / (DT * STEPS_PER_FRAME)))
    t = 0.0
    for f in range(frames):
        if on_frame is not None:
            on_frame(t, v)
        I = BIAS + stimulus(t, stim)
        for _ in range(STEPS_PER_FRAME):
            i_na = G_NA * s_na * g["m"] ** 3 * g["h"] * (v - E_NA) * 0.001
            i_k = G_K * s_k * g["n"] ** 4 * (v - E_K) * 0.001
            i_l = G_L * (v - E_CL) * 0.001
            v = v + 1000 * (-(i_na + i_k + i_l) / C) * DT
            v = v + 1000 * (I * 1e-6 / C) * DT
            for k, d in GATES.items():
                vinf = ss(v, d["vh"], d["slope"])
                g[k] = np.clip(g[k] + (vinf - g[k]) / gauss_tau(v, *d["tau"]) * DT, -1, 1)
        t += DT * STEPS_PER_FRAME
    return v


# --- Training and export.
STIM = dict(period=0.05, onset=0.0, offset=0.04, start=0.0, end=40.0, off=0.0)
THETA = np.arange(-85.0, 66.0, 10.0)          # 16 levels
WIDTH = 3.0
LL_SCALE = 0.1
TAU = 0.25
DECAY = float(np.exp(-0.0005 / TAU))
LO, HI = 0.5, 1.5


def features_over(s_na, s_k, seconds, snapshots):
    """Run the cells, keeping the model's running features; return them at
    the given times."""
    n = len(s_na)
    f = np.zeros((n, len(THETA) + 1)); vp = np.zeros(n); out = {}
    def on_frame(t, v):
        nonlocal f, vp
        occ = 1 / (1 + np.exp(-(v[:, None] - THETA) / WIDTH))
        ll = (np.abs(v - vp) * LL_SCALE)[:, None]
        f = DECAY * f + (1 - DECAY) * np.hstack([occ, ll])
        vp = v.copy()
        for s in snapshots:
            if abs(t - s) < 1e-7 + 0.00025:
                out[s] = f.copy()
    simulate(s_na, s_k, STIM, seconds, on_frame=on_frame)
    return out


rng = np.random.default_rng(0)
n = 800
s_na = rng.uniform(LO, HI, n); s_k = rng.uniform(LO, HI, n)
# Snapshots over 1-4 s: the running averages settle by 1 s but keep
# wandering slowly (spike phase against the 0.5 ms sampling), so the MLP
# learns to ignore that.
snaps = [round(1.0 + 0.1 * i, 4) for i in range(31)]
feats = features_over(s_na, s_k, 4.05, snaps)
X = np.vstack([feats[s] for s in snaps]); Y = np.tile(np.stack([s_na, s_k], 1), (len(snaps), 1))
train = np.tile(np.arange(n) < 650, len(snaps))

mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
mlp = MLPRegressor(hidden_layer_sizes=(32, 32), activation="relu", max_iter=3000, alpha=1e-4, random_state=0,
                   learning_rate_init=3e-3, tol=1e-7, n_iter_no_change=50)
mlp.fit((X[train] - mu) / sd, Y[train])
pred = mlp.predict((X[~train] - mu) / sd)
err = np.abs(pred - Y[~train])
print(f"held-out mean abs error: na {err[:, 0].mean():.3f}  k {err[:, 1].mean():.3f}  (range {LO}..{HI})")
print(f"held-out 90th pct error: na {np.percentile(err[:, 0], 90):.3f}  k {np.percentile(err[:, 1], 90):.3f}")

# --- Export: features + MLP, with standardization folded into layer 1.
W = [w.astype(np.float32) for w in mlp.coefs_]; B = [b.astype(np.float32) for b in mlp.intercepts_]
W1 = (W[0] / sd[:, None]).astype(np.float32); B1 = (B[0] - (mu / sd) @ W[0]).astype(np.float32)
K = len(THETA) + 1
c = lambda name, a: numpy_helper.from_array(np.asarray(a, np.float32), name)
inits = [
    c("ones_levels", np.ones((1, len(THETA)))), c("theta", THETA[None, :]), c("inv_width", np.full((1, len(THETA)), 1 / WIDTH)),
    c("ll_scale", [[LL_SCALE]]), c("ones_features", np.ones((1, K))), c("one", [[1.0]]),
    c("w1", W1), c("b1", B1[None, :]), c("w2", W[1]), c("b2", B[1][None, :]), c("w3", W[2]), c("b3", B[2][None, :]),
    c("lo", LO * 0.6), c("hi", HI * 1.4), c("pick_na", [[1.0], [0.0]]), c("pick_k", [[0.0], [1.0]]),
]
mm = lambda a, b, o: helper.make_node("MatMul", [a, b], [o])
nodes = [
    # Occupancy of each voltage level: sigmoid((v - theta) / width).
    mm("v_mv", "ones_levels", "v_levels"),
    helper.make_node("Sub", ["v_levels", "theta"], ["above"]),
    helper.make_node("Mul", ["above", "inv_width"], ["above_scaled"]),
    helper.make_node("Sigmoid", ["above_scaled"], ["occupancy"]),
    # Line length |v - v_prev|, scaled.
    helper.make_node("Sub", ["v_mv", "v_prev"], ["rise"]), helper.make_node("Sub", ["v_prev", "v_mv"], ["fall"]),
    helper.make_node("Relu", ["rise"], ["rise_pos"]), helper.make_node("Relu", ["fall"], ["fall_pos"]),
    helper.make_node("Add", ["rise_pos", "fall_pos"], ["abs_change"]),
    helper.make_node("Mul", ["abs_change", "ll_scale"], ["line_length"]),
    helper.make_node("Concat", ["occupancy", "line_length"], ["sample"], axis=1),
    # Running average: f = decay * f_prev + (1 - decay) * sample.
    mm("decay", "ones_features", "decay_row"),
    helper.make_node("Sub", ["ones_features", "decay_row"], ["gain_row"]),
    helper.make_node("Mul", ["decay_row", "f_prev"], ["kept"]),
    helper.make_node("Mul", ["gain_row", "sample"], ["added"]),
    helper.make_node("Add", ["kept", "added"], ["f"]),
    # The MLP.
    mm("f", "w1", "z1"), helper.make_node("Add", ["z1", "b1"], ["a1"]), helper.make_node("Relu", ["a1"], ["h1"]),
    mm("h1", "w2", "z2"), helper.make_node("Add", ["z2", "b2"], ["a2"]), helper.make_node("Relu", ["a2"], ["h2"]),
    mm("h2", "w3", "z3"), helper.make_node("Add", ["z3", "b3"], ["estimate_raw"]),
    helper.make_node("Clip", ["estimate_raw", "lo", "hi"], ["estimate"]),
    mm("estimate", "pick_na", "na_scale"), mm("estimate", "pick_k", "k_scale"),
    helper.make_node("Mul", ["v_mv", "one"], ["v_next"]),
]
graph = helper.make_graph(
    nodes, "twin_fit",
    [helper.make_tensor_value_info(nm, TensorProto.FLOAT, sh) for nm, sh in
     [("v_mv", [1, 1]), ("v_prev", [1, 1]), ("f_prev", [1, K]), ("decay", [1, 1])]],
    [helper.make_tensor_value_info(nm, TensorProto.FLOAT, sh) for nm, sh in
     [("na_scale", [1, 1]), ("k_scale", [1, 1]), ("f", [1, K]), ("v_next", [1, 1])]],
    initializer=inits,
    doc_string="Infers a giant-squid HH cell's Na and K conductance scales from its voltage under a 0-40 uA/cm2 ramp "
               "every 50 ms: running voltage-level occupancies and line length, then an MLP trained on simulations.",
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)

# --- Check: step the exported model run by run on new cells.
sess = ort.InferenceSession(str(OUT))
tests = [(1.0, 1.0), (0.6, 1.3), (1.4, 0.7), (0.8, 0.8), (1.3, 1.4)]
for sna, sk in tests:
    state = dict(v_prev=np.zeros((1, 1), np.float32), f_prev=np.zeros((1, K), np.float32))
    est = []
    def on_frame(t, v):
        na, k, f, vn = sess.run(None, dict(v_mv=np.array([[v[0]]], np.float32), decay=np.array([[DECAY]], np.float32), **state))
        state["v_prev"], state["f_prev"] = vn, f
        est.append((t, na[0, 0], k[0, 0]))
    simulate([sna], [sk], STIM, 4.0, on_frame=on_frame)
    at = lambda T: min(est, key=lambda e: abs(e[0] - T))
    print(f"truth na {sna} k {sk}: " + "  ".join(f"t={T}s ({at(T)[1]:.2f}, {at(T)[2]:.2f})" for T in (0.5, 1.0, 2.0, 3.0, 4.0)))
