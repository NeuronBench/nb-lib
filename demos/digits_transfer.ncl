# Transfer learning: realistic neurons learn to do what an ANN does, layer
# by layer, from the ANN's own activity.
#
# The teacher, digits_binary (models/make_digits_binary.py), reads an 8x8
# digit with 32 binary hidden units and a linear readout (98% on images it
# never saw). It was made to be copied: each hidden unit is on when a
# weighted sum of the pixels crosses a threshold, which is what a neuron
# with excitatory and inhibitory synapses can compute.
#
# The realistic twin has one layer of cells per ANN layer:
#
# - 64 input cells, one per pixel, driven by a stream of digit images (the
#   `digits` canvas), plus one cell that always fires (it lets the cells
#   above learn their thresholds). The ANN sees the same images.
# - 32 hidden cells: input -> hidden synapses, excitatory and plastic.
# - 10 output cells, one per digit: hidden -> output synapses, plastic.
# - An inhibitory partner for every input and hidden cell, which fires
#   when its partner does and inhibits the layer above through plastic
#   synapses of its own. Real neurons are excitatory or inhibitory, never
#   both, so this is how the twin gets the ANN's negative weights.
#
# All are one-compartment cells with the `thalamocortical` Na+ and K+
# channels of channels.ncl: they rest near -64 mV and fire from about
# 60 Hz up as their drive crosses threshold. The plastic synapses unbind
# in 5 ms, so a cell adds up its inputs' rates.
#
# The ANN is the teacher, and injects nothing: its hidden code gives each
# hidden cell a target firing rate (`rate` Hz when its unit is on, 0 when
# off), and its answer gives each output cell one (`TargetRate`). The
# plastic synapses learn by ReSuMe (plasticity.supervised_synapse), a
# spike-timing rule: each presynaptic spike leaves a 17 ms trace; while
# the trace lasts the synapse strengthens at the target rate, and every
# postsynaptic spike that falls within it weakens the synapse. An
# excitatory synapse therefore grows while its cell fires below the
# target and shrinks while it fires above; an inhibitory one does the
# opposite. Each cell is a perceptron being trained on the ANN unit's
# output, and learning stops where the cells fire as the ANN asks.
#
# Measured (nb-sim, GPU kernel, the defaults): after 9 passes over the 300
# training images, with the teacher removed and 0.3 s per image, the
# output cells name 91 of the 100 held-out images (the teacher: 98; the
# cells before learning: none, they are silent). An offline copy of the
# network (same cells, synapses and rule) reaches 94%, with its hidden
# cells agreeing with their ANN units on about 86% of unit-image pairs:
# the output layer learns to read the code the hidden cells actually
# produce, so the copy below it need not be exact.
#
# `wave` adds a traveling wave of inhibition: three interneurons, one per
# layer, fire for `wave_on_ms` of every `wave_period_ms`, each
# `wave_lag_ms` after the one below, so each layer in turn falls silent
# and is released. In an offline copy of this network it slowed learning
# (78% after 9 passes against 94% without, and 68% with no lag between
# layers): the rule compares firing rates, and the wave takes spikes away
# without making the comparison sharper. It needs frames of a millisecond
# or so (NB_STEPS_PER_FRAME=100 or less) to keep its timing.
#
# The Readouts window scores the output cells: the one with the most
# spikes during an image is the twin's answer. To see what was learned,
# set `teacher` to 0 (the ANN is removed; learning stops, and the input
# alone drives the network) and `stream` to 1 (images neither network
# trained on). Learned weights survive slider changes.
#
# Learning takes several passes over the 300 training images (30 simulated
# seconds each). Natively, more steps per frame run about 0.2 simulated
# seconds per second on the GPU:
#
#   NB_STEPS_PER_FRAME=1000 NB_SCENE=../nb-lib/demos/digits_transfer.ncl cargo run --release --bin bevy
#
# At 1000 steps a frame is 10 ms, and spike counts reach the Readouts
# window a frame or two late, in the next image's tally: its score reads
# near 45% while the cells are in fact right about 90% of the time. For a
# fair score raise `frame_sec` to 0.3 when testing, or use fewer steps per
# frame.
let plasticity = import "../plasticity.ncl" in
let channels = import "../channels.ncl" in
let stream = import "../models/digit_stream.ncl" in
let ungated = fun ions => { ion_selectivity = ions, activation = null, inactivation = null } in
let cell = {
  segments = [{ id = 1, x = 0.0, y = 0.0, z = 0.0, r = 8.0, type = 1, parent = -1 }],
  membranes = [{
    capacitance_farads_per_square_cm = 1.0e-6,
    membrane_channels = [
      { channel = channels.thalamocortical.na, siemens_per_square_cm = 0.09 },
      { channel = channels.thalamocortical.k, siemens_per_square_cm = 0.01 },
      { channel = channels.giant_squid.leak, siemens_per_square_cm = 0.3e-3 },
      { channel = ungated { k = 0.0, na = 1.0, cl = 0.0, ca = 0.0 }, siemens_per_square_cm = 0.06e-3 },
    ],
  }],
} in
let side = 8 in
let pixels = std.array.range 0 (side * side) in
let n_hidden = 32 in
let hiddens = std.array.range 0 n_hidden in
let digits = std.array.range 0 10 in
# Neuron indices: input cells, the always-on cell, their inhibitory
# partners, hidden cells, their partners, output cells, wave interneurons.
let always_on = side * side in
let n_in = side * side + 1 in
let ins = std.array.range 0 n_in in
let first_in_partner = n_in in
let first_hidden = 2 * n_in in
let first_hidden_partner = first_hidden + n_hidden in
let first_digit = first_hidden_partner + n_hidden in
let first_wave = first_digit + 10 in
let soma = fun n => { neuron = n, segment = 1 } in
let steady = fun current => {
  envelope = { period_sec = 1.0, onset_sec = 0.0, offset_sec = 1.0 },
  current_shape = { type = 'SquareWave, on_current_uamps_per_square_cm = current, off_current_uamps_per_square_cm = current },
} in
let place = fun x y z stimulators => {
  neuron = cell,
  location = { x_mm = x, y_mm = y, z_mm = z },
  stimulator_segments = std.array.map (fun s => { segment = 1, stimulator = s }) stimulators,
} in
let grid_x = fun p => (p % side) * 0.15 - 0.5 in
let grid_y = fun p => 0.5 - (std.number.floor (p / side)) * 0.15 in
{
  params = {
    teacher
      | nb.Slider { min = 0, max = 1 }
      | doc "1: the ANN teaches (target rates, learning on); 0: the ANN is removed and the input alone drives the network"
      | default = 1,
    stream
      | nb.Slider { min = 0, max = 1 }
      | doc "0: the 300 training images; 1: 100 images neither network trained on"
      | default = 0,
    frame_sec
      | nb.Slider { min = 0.05, max = 0.5 }
      | doc "Simulated seconds each image is shown"
      | default = 0.1,
    pixel_drive
      | nb.Slider { min = 0, max = 30 }
      | doc "µA/cm² into an input cell for a white pixel, on top of 3.5 that holds every input cell just under threshold"
      | default = 10,
    rate
      | nb.Slider { min = 10, max = 300 }
      | doc "Target rate (Hz) of a hidden cell whose ANN unit is on, and of the output cell of the ANN's answer"
      | default = 150,
    learning_rate
      | nb.Slider { min = 0, max = 0.005 }
      | doc "ReSuMe rate of the input -> hidden synapses: efficacy change per unit of presynaptic trace per missing (or extra) spike"
      | default = 0.0005,
    output_learning_rate
      | nb.Slider { min = 0, max = 0.005 }
      | doc "ReSuMe rate of the hidden -> output synapses"
      | default = 0.0005,
    max_weight
      | nb.Slider { min = 5, max = 500 }
      | doc "AMPA conductance multiplier of a plastic excitatory synapse at efficacy 1 (about 150, spread over the active inputs, brings a cell to threshold)"
      | default = 50,
    inhibition
      | nb.Slider { min = 0, max = 8 }
      | doc "Conductance at efficacy 1 of a plastic inhibitory synapse, relative to an excitatory one (2 about balances it: K+ has half the driving force)"
      | default = 2,
    wave
      | nb.Slider { min = 0, max = 1 }
      | doc "1: a traveling wave of inhibition paces the layers"
      | default = 0,
    wave_period_ms
      | nb.Slider { min = 10, max = 100 }
      | doc "The wave's period"
      | default = 25,
    wave_on_ms
      | nb.Slider { min = 1, max = 50 }
      | doc "How long of each period a layer's wave interneuron fires"
      | default = 10,
    wave_lag_ms
      | nb.Slider { min = 0, max = 20 }
      | doc "Delay of the wave from one layer to the next"
      | default = 3,
  },

  scene | nb.Scene =
    let images = if params.stream < 0.5 then stream.train else stream.test in
    let waving = params.wave >= 0.5 in
    let kinetics = { rise_sec = 1.0e-3, decay_sec = 5.0e-3 } in
    let excite = fun rate pre post => plasticity.supervised_synapse {
      pre_neuron = pre, pre_segment = 0, post_neuron = post, post_segment = 0,
      learning_rate = rate, initial_efficacy = 0.02, max_weight = params.max_weight, binding = kinetics,
    } in
    let inhibit = fun rate pre post => plasticity.inhibitory_synapse {
      pre_neuron = pre, pre_segment = 0, post_neuron = post, post_segment = 0,
      learning_rate = rate, initial_efficacy = 0.02, strength = params.max_weight * params.inhibition, binding = kinetics,
    } in
    # A cell drives its inhibitory partner one to one: a fixed synapse
    # strong enough for the partner to follow every spike.
    let onto_partner = fun pre post => plasticity.supervised_synapse {
      pre_neuron = pre, pre_segment = 0, post_neuron = post, post_segment = 0,
      learning_rate = 0, initial_efficacy = 1, max_weight = 1500,
    } in
    # A wave interneuron silences its whole layer while it fires.
    let wave_onto = fun k post => plasticity.inhibitory_synapse {
      pre_neuron = first_wave + k, pre_segment = 0, post_neuron = post, post_segment = 0,
      strength = 300, binding = { rise_sec = 0.5e-3, decay_sec = 3.0e-3 },
    } in
    let wave_cell = fun k =>
      let onset = k * params.wave_lag_ms * 1.0e-3 in
      place (-1.0) 0.6 (k - 2.0) [{
        envelope = { period_sec = params.wave_period_ms * 1.0e-3, onset_sec = onset, offset_sec = onset + params.wave_on_ms * 1.0e-3 },
        current_shape = { type = 'SquareWave, on_current_uamps_per_square_cm = 10.0, off_current_uamps_per_square_cm = 0.0 },
      }] in
    # What feeds the output layer: the hidden cells and the always-on cell,
    # and their partners.
    let to_output = std.array.map (fun h => first_hidden + h) hiddens @ [always_on] in
    let to_output_partners = std.array.map (fun h => first_hidden_partner + h) hiddens @ [first_in_partner + always_on] in
    {
      neurons =
        std.array.map (fun p => place (grid_x p) (grid_y p) (-2.0) [steady 3.5]) pixels
        @ [place 0.85 0.5 (-2.0) [steady 10.0]]
        @ std.array.map (fun p => place (grid_x p) (grid_y p) (-2.3) []) pixels
        @ [place 0.85 0.5 (-2.3) []]
        @ std.array.map (fun h => place (h * 0.1 - 1.6) 0.0 (-1.0) []) hiddens
        @ std.array.map (fun h => place (h * 0.1 - 1.6) (-0.3) (-1.0) []) hiddens
        @ std.array.map (fun d => place (d * 0.3 - 1.35) 0.0 0.0 []) digits
        @ (if waving then std.array.map wave_cell [0, 1, 2] else []),
      synapses =
        std.array.flat_map (fun h => std.array.map (fun i => excite params.learning_rate i (first_hidden + h)) ins) hiddens
        @ std.array.flat_map (fun h => std.array.map (fun i => inhibit params.learning_rate (first_in_partner + i) (first_hidden + h)) ins) hiddens
        @ std.array.flat_map (fun d => std.array.map (fun pre => excite params.output_learning_rate pre (first_digit + d)) to_output) digits
        @ std.array.flat_map (fun d => std.array.map (fun pre => inhibit params.output_learning_rate pre (first_digit + d)) to_output_partners) digits
        @ std.array.map (fun i => onto_partner i (first_in_partner + i)) ins
        @ std.array.map (fun h => onto_partner (first_hidden + h) (first_hidden_partner + h)) hiddens
        @ (
          if waving then
            std.array.map (fun i => wave_onto 0 i) ins
            @ std.array.map (fun h => wave_onto 1 (first_hidden + h)) hiddens
            @ std.array.map (fun d => wave_onto 2 (first_digit + d)) digits
          else []
        ),
      canvases = [
        {
          name = "digits",
          width = side,
          height = side,
          taps = std.array.map soma pixels,
          max_uamps_per_square_cm = params.pixel_drive,
          frames = std.array.map (fun i => i.pixels) images,
          frame_sec = params.frame_sec,
          labels = std.array.map (fun i => i.label) images,
        },
      ],
      readouts = [
        {
          name = "output cells vs. labels",
          taps = std.array.map (fun d => soma (first_digit + d)) digits,
          canvas = "digits",
          spike_threshold_mv = -20,
        },
        {
          name = "hidden cells",
          taps = std.array.map (fun h => soma (first_hidden + h)) hiddens,
          canvas = "digits",
          spike_threshold_mv = -20,
          labeled = false,
        },
      ],
      models =
        if params.teacher < 0.5 then []
        else [
          {
            url = "../models/digits_binary.onnx",
            interval_sec = 0.005,
            inputs = [{ type = 'Canvas, name = "digits" }],
            outputs = [
              { type = 'TargetRate, taps = std.array.map (fun d => soma (first_digit + d)) digits, scale_hz = params.rate },
              { type = 'TargetRate, taps = std.array.map (fun h => soma (first_hidden + h)) hiddens, scale_hz = params.rate },
            ],
          },
        ],
    },
}
