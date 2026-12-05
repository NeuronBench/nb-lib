"""Generate the ONNX models used by nb-lib scenes.

    uv run --with onnx --with numpy python -I models/make_models.py

Rerun after editing; commit the regenerated .onnx files.
"""

import pathlib

import onnx
from onnx import TensorProto, helper

OUT = pathlib.Path(__file__).resolve().parent


def save(name, nodes, inputs, outputs, doc):
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in inputs],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs],
        doc_string=doc,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / f"{name}.onnx")


# A saturating proportional controller: drive = tanh(gain * (target - v)).
# The scene scales `drive` (in [-1, 1]) to a current.
save(
    "voltage_clamp",
    [
        helper.make_node("Sub", ["target_mv", "v_mv"], ["error_mv"]),
        helper.make_node("Mul", ["error_mv", "gain_per_mv"], ["scaled"]),
        helper.make_node("Tanh", ["scaled"], ["drive"]),
    ],
    inputs=[("v_mv", [1, 1]), ("target_mv", [1, 1]), ("gain_per_mv", [1, 1])],
    outputs=[("drive", [1, 1])],
    doc="Soft voltage clamp: drive = tanh(gain_per_mv * (target_mv - v_mv)).",
)


# A line-length seizure detector driving inhibitory interneurons, as in
# responsive neurostimulation: the feature is the mean absolute voltage
# change of N cells since the last run, smoothed by a leaky integrator whose
# state comes back through a Feedback input. The alarm is a sigmoid of the
# smoothed line length against a threshold. Like a responsive stimulator's
# fixed-length burst, the stimulation then holds: it follows the alarm up at
# once and decays by `hold` per run after it clears, so a few cells left
# firing don't rebuild the storm. It drives M interneurons.
#
#   ll     = decay * ll_prev + (1 - decay) * mean_i |v_i - v_prev_i|
#   alarm  = sigmoid(sharpness * (ll - threshold_mv))
#   burst  = max(alarm, hold * burst_prev)
#   stim_j = burst * clip(enabled, 0, 1)   (one per interneuron)
#
# `enabled` can be a constant or a live `Switch` input.
#
# Inputs:  v_mv [1, N] (Voltages), v_prev [1, N] (Feedback of v_next),
#          ll_prev [1, 1] (Feedback of ll), burst_prev [1, 1] (Feedback of
#          burst), and [1, 1] Constants threshold_mv, sharpness, decay,
#          hold, enabled.
# Outputs: stim [1, M] (InjectCurrent), v_next, ll, burst and alarm
#          (Ignore; v_next, ll and burst are fed back).
def seizure_detector(n, m):
    import numpy as np
    from onnx import numpy_helper

    inits = [
        numpy_helper.from_array(np.full((n, 1), 1.0 / n, np.float32), "mean_over_cells"),
        numpy_helper.from_array(np.ones((1, n), np.float32), "ones_n"),
        numpy_helper.from_array(np.ones((1, m), np.float32), "ones_m"),
        numpy_helper.from_array(np.ones((1, 1), np.float32), "one"),
        numpy_helper.from_array(np.array(0.0, np.float32), "clip_lo"),
        numpy_helper.from_array(np.array(1.0, np.float32), "clip_hi"),
    ]
    nodes = [
        # |v - v_prev| without Abs: relu(v - v_prev) + relu(v_prev - v).
        helper.make_node("Sub", ["v_mv", "v_prev"], ["rise"]),
        helper.make_node("Sub", ["v_prev", "v_mv"], ["fall"]),
        helper.make_node("Relu", ["rise"], ["rise_pos"]),
        helper.make_node("Relu", ["fall"], ["fall_pos"]),
        helper.make_node("Add", ["rise_pos", "fall_pos"], ["abs_change"]),
        helper.make_node("MatMul", ["abs_change", "mean_over_cells"], ["line_length"]),
        # ll = decay * ll_prev + (1 - decay) * line_length
        helper.make_node("Mul", ["decay", "ll_prev"], ["kept"]),
        helper.make_node("Sub", ["one", "decay"], ["gain"]),
        helper.make_node("Mul", ["gain", "line_length"], ["added"]),
        helper.make_node("Add", ["kept", "added"], ["ll"]),
        helper.make_node("Sub", ["ll", "threshold_mv"], ["excess"]),
        helper.make_node("Mul", ["excess", "sharpness"], ["logit"]),
        helper.make_node("Sigmoid", ["logit"], ["alarm"]),
        # max(alarm, held) without Max: held + relu(alarm - held).
        helper.make_node("Mul", ["hold", "burst_prev"], ["held"]),
        helper.make_node("Sub", ["alarm", "held"], ["rise_above"]),
        helper.make_node("Relu", ["rise_above"], ["topped_up"]),
        helper.make_node("Add", ["held", "topped_up"], ["burst"]),
        helper.make_node("Clip", ["enabled", "clip_lo", "clip_hi"], ["switch"]),
        helper.make_node("Mul", ["burst", "switch"], ["gated"]),
        helper.make_node("MatMul", ["gated", "ones_m"], ["stim"]),
        # The voltages again, as an output to feed back (not an Identity,
        # which the importer drops).
        helper.make_node("Mul", ["v_mv", "ones_n"], ["v_next"]),
    ]
    scalar = [1, 1]
    graph = helper.make_graph(
        nodes,
        "seizure_detector",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in [
            ("v_mv", [1, n]), ("v_prev", [1, n]), ("ll_prev", scalar), ("burst_prev", scalar),
            ("threshold_mv", scalar), ("sharpness", scalar), ("decay", scalar), ("hold", scalar), ("enabled", scalar),
        ]],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in [
            ("stim", [1, m]), ("v_next", [1, n]), ("ll", scalar), ("burst", scalar), ("alarm", scalar),
        ]],
        initializer=inits,
        doc_string=f"Line-length seizure detector over {n} cells driving {m} interneurons.",
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / "seizure_detector.onnx")

    # Check: a quiet then a firing population, run after run.
    from onnx.reference import ReferenceEvaluator

    ref = ReferenceEvaluator(model)
    v_prev, ll, burst = np.full((1, n), -70.0, np.float32), np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32)
    consts = dict(threshold_mv=np.array([[2.0]], np.float32), sharpness=np.array([[4.0]], np.float32),
                  decay=np.array([[0.9]], np.float32), hold=np.array([[0.99]], np.float32),
                  enabled=np.array([[1.0]], np.float32))
    for run in range(160):
        firing = 30 <= run < 60
        v = np.full((1, n), (30.0 if run % 2 else -70.0) if firing else -70.0, np.float32)
        stim, v_prev, ll, burst, alarm = ref.run(None, dict(v_mv=v, v_prev=v_prev, ll_prev=ll, burst_prev=burst, **consts))
        if run == 29:
            assert alarm[0, 0] < 0.01 and stim.shape == (1, m), (alarm, stim.shape)
        if run == 59:
            assert alarm[0, 0] > 0.99 and np.allclose(stim, burst[0, 0]) and burst[0, 0] > 0.99, (alarm, burst)
        if run == 140:
            # Quiet again: the alarm is off but the burst still holds.
            assert alarm[0, 0] < 0.01 and 0.3 < burst[0, 0] < 0.95, (alarm, burst)
            held = burst[0, 0]
    assert burst[0, 0] < held, (burst, held)
    # A switch painted below 0 stimulates nothing, rather than negatively.
    stim, *_ = ref.run(None, dict(v_mv=v, v_prev=v_prev, ll_prev=ll, burst_prev=np.ones((1, 1), np.float32),
                                  **{**consts, "enabled": np.array([[-1.0]], np.float32)}))
    assert np.all(stim == 0), stim


seizure_detector(16, 4)


# Neuromodulation of a thalamic relay, from one arousal level: acetylcholine
# and noradrenaline close the relay cells' K+ leak and silence the
# reticular nucleus's rhythmic inhibition as arousal rises, so both scale
# with sleepiness = 1 - clip(arousal, 0, 1), one value per relay cell (or
# per reticular synapse).
#
# Inputs:  arousal [1, 1] (a live Slider).
# Outputs: k_leak [1, N] (ScaleConductance of the relay cells' K+ leak),
#          reticular [1, N] (SynapticGain of the reticular synapses).
def brain_state(n):
    import numpy as np
    from onnx import numpy_helper

    c = lambda name, a: numpy_helper.from_array(np.asarray(a, np.float32), name)
    graph = helper.make_graph(
        [
            helper.make_node("Clip", ["arousal", "zero", "one"], ["awake"]),
            helper.make_node("Sub", ["one", "awake"], ["sleepiness"]),
            helper.make_node("MatMul", ["sleepiness", "ones_n"], ["k_leak"]),
            helper.make_node("MatMul", ["sleepiness", "ones_n"], ["reticular"]),
        ],
        "brain_state",
        [helper.make_tensor_value_info("arousal", TensorProto.FLOAT, [1, 1])],
        [helper.make_tensor_value_info(n_, TensorProto.FLOAT, [1, n]) for n_ in ("k_leak", "reticular")],
        initializer=[c("zero", 0.0), c("one", 1.0), c("ones_n", np.ones((1, n)))],
        doc_string="Thalamic neuromodulation: sleepiness = 1 - clip(arousal, 0, 1) scales the relay cells' K+ leak and the reticular inhibition.",
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / "brain_state.onnx")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(OUT / "brain_state.onnx"))
    for a, want in [(1.0, 0.0), (0.0, 1.0), (0.25, 0.75), (2.0, 0.0), (-1.0, 1.0)]:
        k, r = sess.run(None, {"arousal": np.array([[a]], np.float32)})
        assert k.shape == (1, n) and np.allclose(k, want) and np.allclose(r, want), (a, k[0, 0], r[0, 0])


brain_state(28 * 28)
