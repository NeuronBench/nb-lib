# Why you don't see in your sleep: a thalamic relay that a brain-state
# model switches between relaying an image faithfully to cortex, where the
# MNIST CNN reads it, and rhythmic bursting that lets it through only in
# flashes.
#
# Layers (single compartments):
# - 784 thalamic relay cells, 28x28, with the `thalamocortical` channels
#   of channels.ncl: fast Na+ and K+ (threshold near -50 mV), a T-type
#   Ca2+ channel, an HCN channel, and leaks (Cl-, Na+, and a K+ leak that
#   neuromodulators close). The `image` canvas drives them: an MNIST digit
#   (the `sample` slider), up to `pixel_drive` µA/cm² for a white pixel.
# - One reticular-nucleus cell (behind the grid), which fires a burst
#   `rhythm_hz` times a second and inhibits every relay cell through fast
#   GABA receptors on a K+ channel. (Real reticular cells make that rhythm
#   together with the relay cells; a stimulator paces this one.)
# - 784 cortical cells, one per relay cell, passive, each excited by its
#   relay cell through AMPA-like receptors that unbind in 20 ms, so a
#   cortical cell's voltage tracks its relay cell's firing rate.
# - The MNIST CNN (models/mnist_softmax.onnx) reads the cortical voltages
#   and drives a row of ten digit cells in front, 0 to 9 from left to
#   right. The digit row stands `digit_row_z` in front of the cortex: the
#   Models window draws a model's layers 250 µm apart going back from the
#   cells it drives, so the CNN's layers fill the gap and the scene reads
#   back to front as reticular cell, relay, cortex, CNN, digits.
#
# The brain-state model (models/brain_state.onnx, made by make_models.py)
# has one live slider in the Models window, `arousal`. Awake (1), it
# closes the relay cells' K+ leak and silences the reticular inhibition,
# as acetylcholine and noradrenaline do: dark relay cells rest near
# -62 mV with their T channels inactivated, and lit ones fire steadily in
# proportion to their pixel, so the cortex gets the digit (a white pixel's
# cortical cell sits near -53 mV, a dark one's near -97 mV) and the CNN
# names it. Asleep (0), the K+ leak opens (dark cells rest near -72 mV) and
# every reticular volley hyperpolarizes the relay cells to about -87 mV,
# which de-inactivates their T channels: the release ends in a Ca2+ spike
# crowned by a burst, and lit cells otherwise sit silent near -50 mV. The
# digit reaches cortex in flashes, on the rhythm.
#
# Checked natively (sample 6, a 3; GPU kernel): awake, and at arousal 0.5,
# the CNN answers 3 with probability 1 throughout. Asleep its answer
# follows the 3 Hz rhythm: 3 with probability near 1 for about half of
# each cycle, after each burst, and between bursts a guess of 6 or 8 at
# about 0.5.
#
# Moving a slider in the Scene window respawns the cells; `arousal` and the
# canvas keep their settings through it.
let channels = import "../channels.ncl" in
let samples = import "../models/mnist_samples.ncl" in

# ASCII art (. - + #) to 784 values in 0..1, row-major.
let levels_of = fun art =>
  let level = fun c =>
    if c == "#" then 1.0
    else if c == "+" then 0.6667
    else if c == "-" then 0.3333
    else if c == "." || c == " " then 0
    else std.fail_with "unknown pixel `%{c}` in a digit drawing: use . - + #" in
  std.array.flat_map (fun row => std.array.map level (std.string.characters row)) (std.string.split "\n" art) in

let ungated = fun ions => { ion_selectivity = ions, activation = null, inactivation = null } in
let only_k = { k = 1.0, na = 0.0, cl = 0.0, ca = 0.0 } in
let only_na = { k = 0.0, na = 1.0, cl = 0.0, ca = 0.0 } in
let cation = { k = 0.5, na = 0.5, cl = 0.0, ca = 0.0 } in
let one_segment = fun radius => [{ id = 1, x = 0.0, y = 0.0, z = 0.0, r = radius, type = 1, parent = -1 }] in

# The K+ leak's place in the relay cell's channel list: the brain-state
# model scales it.
let k_leak_channel = 4 in
let relay_cell = {
  segments = one_segment 6.0,
  membranes = [{
    capacitance_farads_per_square_cm = 1.0e-6,
    membrane_channels = [
      { channel = channels.thalamocortical.na, siemens_per_square_cm = 0.09 },
      { channel = channels.thalamocortical.k, siemens_per_square_cm = 0.01 },
      { channel = channels.giant_squid.leak, siemens_per_square_cm = 0.3e-3 },
      { channel = ungated only_na, siemens_per_square_cm = 0.06e-3 },
      { channel = ungated only_k, siemens_per_square_cm = 0.25e-3 },
      { channel = channels.thalamocortical.t_type, siemens_per_square_cm = 2.0e-3 },
      { channel = channels.thalamocortical.hcn, siemens_per_square_cm = 0.1e-3 },
    ],
  }],
} in
# A passive cell with a 5 ms time constant.
let cortical_cell = {
  segments = one_segment 6.0,
  membranes = [{
    capacitance_farads_per_square_cm = 1.0e-6,
    membrane_channels = [{ channel = channels.giant_squid.leak, siemens_per_square_cm = 0.2e-3 }],
  }],
} in
let hh_cell = fun radius => {
  segments = one_segment radius,
  membranes = [{
    capacitance_farads_per_square_cm = 1.0e-6,
    membrane_channels = [
      { channel = channels.giant_squid.na, siemens_per_square_cm = 0.12 },
      { channel = channels.giant_squid.k, siemens_per_square_cm = 0.036 },
      { channel = channels.giant_squid.leak, siemens_per_square_cm = 0.3e-3 },
    ],
  }],
} in

# Spike-triggered release: the cleft fills while the terminal is above
# about -20 mV and clears with a 1 ms time constant.
let release = fun transmitter_name => {
  transmitter = transmitter_name,
  transmitter_pump_params = {
    target_concentration = { min_molar = 1.0e-4, max_molar = 1.1e-2, slope = 2.0, v_at_half_max_mv = -20.0 },
    time_constant = { type = 'Gaussian, v_at_max_tau_mv = 0.0, c_base = 1.0e-3, c_amp = 0.0, sigma = 1.0 },
  },
} in
# A synapse of g S/cm² moves the cell like g * 1e-9 S/cm² of its own
# membrane. Synapses name segments by their place in the list (0 here).
let synapse = fun args => {
  pre_neuron = args.pre,
  pre_segment = 0,
  post_neuron = args.post,
  post_segment = 0,
  synapse_membranes = {
    cleft_solution = { k = 5.0e-3, na = 145.0e-3, cl = 110.0e-3, ca = 2.5e-3 },
    transmitter_concentrations = { glutamate_molar = 1.0e-4, gaba_molar = 1.0e-4 },
    presynaptic_pumps = [release args.transmitter],
    postsynaptic_receptors = [{
      membrane_channel = { channel = ungated args.ions, siemens_per_square_cm = args.g },
      neurotransmitter_sensitivity = { transmitter = args.transmitter, concentration_at_half_max_molar = 3.0e-3, slope = 2000.0 },
      binding = { rise_sec = 1.0e-3, decay_sec = args.decay },
    }],
    surface_area_square_mm = 1.0e-6,
  },
} in

let side = 28 in
let pixels = std.array.range 0 (side * side) in
let digits = std.array.range 0 10 in
# Neuron indices: relay cells, cortical cells, the reticular cell, digits.
let first_cortex = side * side in
let reticular = 2 * side * side in
let first_digit = reticular + 1 in
let soma = fun n => { neuron = n, segment = 1 } in
let grid_x = fun p => ((p % side) - side / 2) * 0.04 in
# The CNN is about 14 layers deep, so this keeps its deepest layer just in
# front of the cortex.
let digit_row_z = 3.75 in
let grid_y = fun p => 0.6 - (std.number.floor (p / side)) * 0.04 in

# The CNN's calibration: cortical voltages from an unlit pixel's (black) to
# a white pixel's while awake (255).
let cortex_dark_mv = -97.4 in
let cortex_white_mv = -53.0 in
{
  params = {
    sample
      | nb.Slider { min = 0, max = 19 }
      | doc "MNIST test image on the canvas (two per digit): moving this slider repaints it"
      | default = 6,
    pixel_drive
      | nb.Slider { min = 0, max = 40 }
      | doc "µA/cm² into a relay cell for a white pixel"
      | default = 15,
    rhythm_hz
      | nb.Slider { min = 0.5, max = 10 }
      | doc "Reticular bursts per second (delta 1-4 Hz, spindles 7-14 Hz)"
      | default = 3,
    drive
      | nb.Slider { min = 0, max = 100 }
      | doc "µA/cm² into a digit cell at probability 1"
      | default = 30,
  },

  scene | nb.Scene =
    let sample = std.number.floor params.sample in
    let canvas_name = "image: sample %{std.string.from_number sample}" in
    let pacing = {
      envelope = { period_sec = 1 / params.rhythm_hz, onset_sec = 0.0, offset_sec = 0.03 },
      current_shape = { type = 'SquareWave, on_current_uamps_per_square_cm = 60.0, off_current_uamps_per_square_cm = 0.0 },
    } in
    {
      neurons =
        std.array.map (fun p => { neuron = relay_cell, location = { x_mm = grid_x p, y_mm = grid_y p, z_mm = -0.5 }, stimulator_segments = [] }) pixels
        @ std.array.map (fun p => { neuron = cortical_cell, location = { x_mm = grid_x p, y_mm = grid_y p, z_mm = 0.0 }, stimulator_segments = [] }) pixels
        @ [{ neuron = hh_cell 40.0, location = { x_mm = 0.0, y_mm = 0.0, z_mm = -1.0 }, stimulator_segments = [{ segment = 1, stimulator = pacing }] }]
        @ std.array.map (fun d => { neuron = hh_cell 25.0, location = { x_mm = (d - 4.5) * 0.12, y_mm = -0.65, z_mm = digit_row_z }, stimulator_segments = [] }) digits,

      # The reticular synapses come first (indices 0-783): the brain-state
      # model gates them by index.
      synapses =
        std.array.map (fun p => synapse { pre = reticular, post = p, transmitter = "GABA", ions = only_k, g = 5.0e6, decay = 15.0e-3 }) pixels
        @ std.array.map (fun p => synapse { pre = p, post = first_cortex + p, transmitter = "Glutamate", ions = cation, g = 2.0e5, decay = 20.0e-3 }) pixels,

      canvases = [
        {
          name = canvas_name,
          width = side,
          height = side,
          taps = std.array.map soma pixels,
          max_uamps_per_square_cm = params.pixel_drive,
          initial = levels_of (std.array.at sample samples).art,
        },
      ],

      models = [
        {
          url = "../models/brain_state.onnx",
          interval_sec = 0.002,
          inputs = [{ type = 'Slider, label = "arousal (1 awake, 0 asleep)", min = 0, max = 1, initial = 1 }],
          outputs = [
            # Sleepiness 0..1 times the K+ leak (closed when awake).
            { type = 'ScaleConductance, taps = std.array.map soma pixels, channel = k_leak_channel, offset = 0, scale = 1 },
            { type = 'SynapticGain, synapses = pixels, offset = 0, scale = 1 },
          ],
        },
        {
          url = "../models/mnist_softmax.onnx",
          interval_sec = 0.002,
          inputs = [{
            type = 'Voltages,
            taps = std.array.map (fun p => soma (first_cortex + p)) pixels,
            offset_mv = cortex_dark_mv,
            scale = 255 / (cortex_white_mv - cortex_dark_mv),
          }],
          outputs = [{ type = 'InjectCurrent, taps = std.array.map (fun d => soma (first_digit + d)) digits, scale_uamps_per_square_cm = params.drive }],
        },
      ],
    },
}
