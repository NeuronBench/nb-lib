let plasticity = import "../plasticity.ncl" in
let default_swc_neuron = import "../default_swc_neuron.ncl" in
let cell = default_swc_neuron [
  { id = 1, x = 0.0, y = 0.0, z = 0.0, r = 0.5, type = 1, parent = -1 },
  { id = 2, x = 0.0, y = -100, z = 0.0, r = 0.5, type = 2, parent = 1 },
  { id = 3, x = 0.0, y = 100, z = 0.0, r = 0.5, type = 4, parent = 1 },
] in
let at = fun i => { neuron = cell, location = { x_mm = i * 0.3, y_mm = 0.0, z_mm = 0.0 }, stimulator_segments = [] } in
let weights = [10, 30, 100, 300, 1000, 3000] in
let n_pre = 6 in
{
  scene | nb.Scene = {
    neurons = std.array.map at (std.array.range 0 (n_pre + std.array.length weights)),
    synapses = std.array.map (fun k => plasticity.supervised_synapse {
      pre_neuron = n_pre - 1, pre_segment = 0, post_neuron = n_pre + k, post_segment = 0,
      learning_rate = 0, initial_efficacy = 1, max_weight = std.array.at k weights,
    }) (std.array.range 0 (std.array.length weights)),
    canvases = [{
      name = "drive", width = n_pre, height = 1,
      taps = std.array.map (fun i => { neuron = i, segment = 1 }) (std.array.range 0 n_pre),
      max_uamps_per_square_cm = 300,
      frames = [[0.03, 0.05, 0.1, 0.15, 0.2, 0.2], [0.03, 0.05, 0.1, 0.15, 0.2, 0.2]],
      frame_sec = 0.5,
      labels = [0, 0],
    }],
    readouts = [
      { name = "pre", taps = std.array.map (fun i => { neuron = i, segment = 1 }) (std.array.range 0 n_pre), canvas = "drive", spike_threshold_mv = -20 },
      { name = "post", taps = std.array.map (fun k => { neuron = n_pre + k, segment = 1 }) (std.array.range 0 (std.array.length weights)), canvas = "drive", spike_threshold_mv = -20 },
    ],
  },
}
