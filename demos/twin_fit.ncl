# A digital twin fitted live: an ONNX model watches one cell and tunes a
# copy of it until the copy fires the same way.
#
# Three identical Hodgkin-Huxley cells (one compartment, giant-squid Na, K
# and leak channels) get the same stimulus: a current ramp from 0 to
# 40 µA/cm² over the first 40 ms of every 50 ms.
#
# - Cell A (left) is the "patient": its Na and K densities are set by the
#   `hidden_na` and `hidden_k` sliders, which the model never sees.
# - Cell B (middle) is the twin: models/twin_fit.onnx reads A's voltage
#   every 0.5 ms and scales B's Na and K conductances (ScaleConductance) by
#   its current estimate of A's.
# - Cell C (right) keeps the default densities, for comparison.
#
# The model is simulation-based inference (made by models/make_twin_fit.py):
# it keeps running averages (250 ms) of how much of the time A's voltage
# sits above each of 16 levels, and of its line length, feeding them back
# to itself as state, and an MLP trained on 800 simulated cells reads the
# two scales from them. Its estimates settle within about a second of
# simulated time and then wobble around the truth by about 0.05; until then
# B's spiking wanders. With the default densities A fires 5 spikes per ramp
# from 6 ms, and so does B once fitted, where C fires 4 from 7 ms. Open the
# Oscilloscope on A, B and C, or the Models window to see the estimate.
#
# It was trained on this cell and this stimulus only, with densities in
# 0.5..1.5: change either and it guesses.
let channels = import "../channels.ncl" in

let hh_cell = fun na_scale k_scale => {
  segments = [{ id = 1, x = 0.0, y = 0.0, z = 0.0, r = 30.0, type = 1, parent = -1 }],
  membranes = [{
    capacitance_farads_per_square_cm = 1.0e-6,
    # The order matters: the model scales channel 0 (Na) and 1 (K).
    membrane_channels = [
      { channel = channels.giant_squid.na, siemens_per_square_cm = 0.12 * na_scale },
      { channel = channels.giant_squid.k, siemens_per_square_cm = 0.036 * k_scale },
      { channel = channels.giant_squid.leak, siemens_per_square_cm = 0.3e-3 },
    ],
  }],
} in
let ramp = {
  envelope = { period_sec = 0.05, onset_sec = 0.0, offset_sec = 0.04 },
  current_shape = {
    type = 'LinearRamp,
    start_current_uamps_per_square_cm = 0.0,
    end_current_uamps_per_square_cm = 40.0,
    off_current_uamps_per_square_cm = 0.0,
  },
} in
let soma = fun n => { neuron = n, segment = 1 } in
{
  params = {
    hidden_na
      | nb.Slider { min = 0.5, max = 1.5 }
      | doc "Cell A's Na conductance, relative to the default (hidden from the model)"
      | default = 1.4,
    hidden_k
      | nb.Slider { min = 0.5, max = 1.5 }
      | doc "Cell A's K conductance, relative to the default (hidden from the model)"
      | default = 0.7,
  },

  scene | nb.Scene =
    let at = fun cell x => { neuron = cell, location = { x_mm = x, y_mm = 0.0, z_mm = 0.0 }, stimulator_segments = [{ segment = 1, stimulator = ramp }] } in
    {
      neurons = [
        at (hh_cell params.hidden_na params.hidden_k) (-0.4),
        at (hh_cell 1.0 1.0) 0.0,
        at (hh_cell 1.0 1.0) 0.4,
      ],
      synapses = [],
      models = [
        {
          url = "../models/twin_fit.onnx",
          interval_sec = 0.0005,
          inputs = [
            { type = 'Voltages, taps = [soma 0], offset_mv = 0, scale = 1 },
            { type = 'Feedback, output = "v_next" },
            { type = 'Feedback, output = "f" },
            # Per-run decay of the running averages: a 250 ms time constant.
            { type = 'Constant, values = [std.number.pow 2.718281828 (-0.0005 / 0.25)] },
          ],
          outputs = [
            { type = 'ScaleConductance, taps = [soma 1], channel = 0, offset = 0, scale = 1 },
            { type = 'ScaleConductance, taps = [soma 1], channel = 1, offset = 0, scale = 1 },
            { type = 'Ignore },
            { type = 'Ignore },
          ],
        },
      ],
    },
}
