# A biological retina in front of the MNIST CNN, and a second copy of the
# CNN reading the photoreceptors directly, so you can see where the
# retina's preprocessing helps the network and where it hurts.
#
# Layers (back to front, all single compartments):
# - 784 cones, 28x28. They rest depolarized in the dark (about -42 mV: a
#   cation "dark current" against a Cl- leak) and release glutamate
#   continuously. Light hyperpolarizes them: painting the `retina` canvas
#   injects outward current, standing in for the photocurrent that light
#   switches off. The canvas window's sliders set the lighting live:
#   `brightness` scales the painted digit, `background` adds uniform light
#   and `gradient` adds light rising from the left edge to the right.
# - 196 horizontal cells, 14x14, each pooling the 5x5 cones around it
#   through AMPA-like receptors, so they hyperpolarize with light over a
#   wide area. They feed back onto the same cones through GABA receptors on
#   a Cl- channel: in the dark they hold the cones down, and light around a
#   cone releases it. That is the receptive-field surround, and it subtracts
#   the local mean light level. (In real retina the feedback is ephaptic
#   and pH-mediated onto the cones' calcium channels; GABA here is a
#   stand-in with the same sign.)
# - 784 ON bipolar cells, one per cone, with a sign-inverting glutamate
#   receptor (mGluR6-like: a negative sensitivity slope, so the channel
#   opens as glutamate falls). They depolarize where there is light.
# - 196 ON ganglion cells, 14x14 Hodgkin-Huxley cells, each fed by a 2x2
#   patch of bipolars. They spike under the digit's strokes; for show.
# - Two rows of ten Hodgkin-Huxley digit cells in front, 0 to 9 from left
#   to right. The left row is driven by the CNN reading the cones
#   ("photoreceptor CNN"), the right row by the same CNN reading the ON
#   bipolars ("bipolar CNN"). Open the Models window to draw each CNN's
#   layers behind its row.
#
# Each CNN maps voltages to 0..255 pixels with a fixed calibration made at
# the default sliders (the dark level is black; a lit stroke of an MNIST
# digit is white), just as a downstream network would be "wired" once and
# then face whatever the lighting does.
#
# What a steady-state model of these layers predicts on the 20 MNIST
# samples (correct out of 20, photoreceptor CNN / bipolar CNN):
#   default lighting                          20 / 20
#   brightness 0.3 (dim)                      15 / 19
#   brightness 0.4, gradient 0.8 (dim+shadow) 13 / 18  (12 without feedback)
#   background 0.8 (gray)                     19 / 12
#   gradient 2 (strong shadow)                17 / 4
# So the surround rescues a dim digit under uneven light, but the bipolars
# saturate when the whole field gets bright. Set the `feedback` parameter
# to 0 to remove the surround and compare (that one reloads the scene; the
# lighting sliders keep their settings through it).
#
# Checked natively on the GPU kernel with the default sample (a 3): both
# rows pick 3 at default lighting; at brightness 0.4, gradient 0.8 the
# photoreceptor row picks 8 and the bipolar row still picks 3, as the
# model predicts.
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

let cation = { k = 0.5, na = 0.5, cl = 0.0, ca = 0.0 } in
let chloride = { k = 0.0, na = 0.0, cl = 1.0, ca = 0.0 } in
let ungated = fun ions => { ion_selectivity = ions, activation = null, inactivation = null } in

# Passive compartments with a 1 ms time constant: 1e-3 S/cm² of Cl- leak
# (reversal about -88.5 mV) on 1 µF/cm², so 1 µA/cm² moves them 1 mV.
let leak = { channel = channels.giant_squid.leak, siemens_per_square_cm = 1.0e-3 } in
let point_cell = fun radius membrane =>
  { segments = [{ id = 1, x = 0.0, y = 0.0, z = 0.0, r = radius, type = 1, parent = -1 }], membranes = [membrane] } in
let cone = point_cell 6.0 {
  capacitance_farads_per_square_cm = 1.0e-6,
  # The dark current: an open cation channel twice the leak.
  membrane_channels = [leak, { channel = ungated cation, siemens_per_square_cm = 2.0e-3 }],
} in
let passive = fun radius => point_cell radius { capacitance_farads_per_square_cm = 1.0e-6, membrane_channels = [leak] } in
let spiking = point_cell 8.0 {
  capacitance_farads_per_square_cm = 1.0e-6,
  membrane_channels = [
    { channel = channels.giant_squid.na, siemens_per_square_cm = 0.12 },
    { channel = channels.giant_squid.k, siemens_per_square_cm = 0.036 },
    { channel = channels.giant_squid.leak, siemens_per_square_cm = 0.3e-3 },
  ],
} in

# Graded release: the cleft concentration relaxes (1 ms) toward a sigmoid of
# the presynaptic voltage.
let release = fun transmitter_name v_half v_slope => {
  transmitter = transmitter_name,
  transmitter_pump_params = {
    target_concentration = { min_molar = 1.0e-4, max_molar = 1.1e-2, slope = v_slope, v_at_half_max_mv = v_half },
    time_constant = { type = 'Gaussian, v_at_max_tau_mv = 0.0, c_base = 1.0e-3, c_amp = 0.0, sigma = 1.0 },
  },
} in
# A receptor half open at 4 mM; a negative slope opens it as transmitter falls.
# A synapse of g S/cm² moves the postsynaptic cell like g * 1e-9 S/cm² of
# its own membrane conductance, so 1e6 matches a passive cell's leak.
let receptor_of = fun ions g transmitter_name sens_slope => {
  membrane_channel = { channel = ungated ions, siemens_per_square_cm = g },
  neurotransmitter_sensitivity = { transmitter = transmitter_name, concentration_at_half_max_molar = 4.0e-3, slope = sens_slope },
} in
# Synapses name segments by their place in the neuron's list (0 here), not
# by id as canvas and model taps do (1 here).
let synapse = fun args => {
  pre_neuron = args.pre,
  pre_segment = 0,
  post_neuron = args.post,
  post_segment = 0,
  synapse_membranes = {
    cleft_solution = { k = 5.0e-3, na = 145.0e-3, cl = 110.0e-3, ca = 2.5e-3 },
    transmitter_concentrations = { glutamate_molar = 1.0e-4, gaba_molar = 1.0e-4 },
    presynaptic_pumps = [args.pump],
    postsynaptic_receptors = [args.receptor],
    surface_area_square_mm = 1.0e-6,
  },
} in

let side = 28 in
let half_side = 14 in
let pixels = std.array.range 0 (side * side) in
let coarse = std.array.range 0 (half_side * half_side) in
let digits = std.array.range 0 10 in
let row_of = fun i n => std.number.floor (i / n) in

# Neuron indices, in order.
let first_hc = side * side in
let first_bipolar = first_hc + half_side * half_side in
let first_ganglion = first_bipolar + side * side in
let first_cone_digit = first_ganglion + half_side * half_side in
let first_bipolar_digit = first_cone_digit + 10 in
# How far left (photoreceptor CNN) and right (bipolar CNN) of the retina's
# axis the two rows of digit cells stand, in mm.
let digit_row_x = 1.5 in

# Horizontal cell h sits over cone (2 row, 2 col) and pools the 5x5 around it.
let window = std.array.range (-2) 3 in
let hc_cones = fun h =>
  let cy = 2 * row_of h half_side in
  let cx = 2 * (h % half_side) in
  std.array.flat_map
    (fun dy => std.array.flat_map
      (fun dx =>
        let y = cy + dy in
        let x = cx + dx in
        if y >= 0 && y < side && x >= 0 && x < side then [y * side + x] else [])
      window)
    window in
# Ganglion g pools the 2x2 bipolars under it.
let ganglion_bipolars = fun g =>
  let y = 2 * row_of g half_side in
  let x = 2 * (g % half_side) in
  [y * side + x, y * side + x + 1, (y + 1) * side + x, (y + 1) * side + x + 1] in

let grid = fun i n spacing z => {
  x_mm = (i % n - (n - 1) / 2) * spacing,
  y_mm = 0.6 - (row_of i n - (n - 1) / 2) * spacing,
  z_mm = z,
} in
let taps_of = fun first count => std.array.map (fun i => { neuron = first + i, segment = 1 }) (std.array.range 0 count) in

# Calibration of each CNN's input, from a steady-state model of these layers
# at the default sliders: dark-adapted level and the level under a lit stroke.
let cone_dark_mv = -42.5 in
let cone_stroke_mv = -56.6 in
let bipolar_dark_mv = -88.2 in
let bipolar_stroke_mv = -40.0 in
{
  params = {
    sample
      | nb.Slider { min = 0, max = 19 }
      | doc "MNIST test image painted on the retina at load (two per digit); Reset in the canvas window restores it"
      | default = 6,
    feedback
      | nb.Slider { min = 0, max = 2 }
      | doc "Strength of horizontal-cell feedback onto the cones, relative to the default; 0 removes the surround"
      | default = 1,
    drive
      | nb.Slider { min = 0, max = 100 }
      | doc "Current into a digit cell at probability 1 (µA/cm²)"
      | default = 40,
  },

  scene | nb.Scene =
    let image = std.array.at (std.number.floor params.sample) samples in
    # µA/cm² of photocurrent suppression at full light.
    let light = 60.0 in
    let cone_glutamate = release "Glutamate" (-50.0) 5.0 in
    {
      neurons =
        std.array.map
          (fun i => {
            neuron = cone,
            location = grid i side 0.04 (-3.6),
            stimulator_segments = [],
          })
          pixels
        @ std.array.map (fun h => { neuron = passive 10.0, location = grid h half_side 0.08 (-3.2), stimulator_segments = [] }) coarse
        @ std.array.map (fun i => { neuron = passive 5.0, location = grid i side 0.04 (-2.8), stimulator_segments = [] }) pixels
        @ std.array.map (fun g => { neuron = spiking, location = grid g half_side 0.08 (-2.2), stimulator_segments = [] }) coarse
        # The digit rows stand apart, left and right, so each CNN's layers
        # (drawn behind the cells its output drives) have room of their own.
        @ std.array.map (fun d => { neuron = spiking, location = { x_mm = -digit_row_x + (d - 4.5) * 0.12, y_mm = -0.25, z_mm = 0.0 }, stimulator_segments = [] }) digits
        @ std.array.map (fun d => { neuron = spiking, location = { x_mm = digit_row_x + (d - 4.5) * 0.12, y_mm = -0.25, z_mm = 0.0 }, stimulator_segments = [] }) digits,

      synapses =
        # Cones -> horizontal cells (sign-preserving).
        std.array.flat_map
          (fun h => std.array.map
            (fun c => synapse { pre = c, post = first_hc + h, pump = cone_glutamate, receptor = receptor_of cation 4.0e4 "Glutamate" 1000.0 })
            (hc_cones h))
          coarse
        # Horizontal cells -> the same cones (feedback, onto Cl-).
        @ std.array.flat_map
          (fun h => std.array.map
            (fun c => synapse {
              pre = first_hc + h,
              post = c,
              pump = release "GABA" (-60.0) 6.0,
              receptor = receptor_of chloride (1.5e5 * params.feedback) "GABA" 1000.0,
            })
            (hc_cones h))
          coarse
        # Cones -> ON bipolars (sign-inverting).
        @ std.array.map
          (fun i => synapse { pre = i, post = first_bipolar + i, pump = cone_glutamate, receptor = receptor_of cation 1.5e6 "Glutamate" (-1000.0) })
          pixels
        # ON bipolars -> ON ganglion cells.
        @ std.array.flat_map
          (fun g => std.array.map
            (fun b => synapse {
              pre = first_bipolar + b,
              post = first_ganglion + g,
              pump = release "Glutamate" (-60.0) 5.0,
              receptor = receptor_of cation 1.0e5 "Glutamate" 1000.0,
            })
            (ganglion_bipolars g))
          coarse,

      canvases = [
        {
          name = "retina",
          width = side,
          height = side,
          taps = taps_of 0 (side * side),
          # Light hyperpolarizes cones: painting injects outward current.
          max_uamps_per_square_cm = -light,
          initial = levels_of image.art,
          # Live lighting, in units of a fully painted cell's light.
          knobs = {
            gain = { label = "brightness (0.3: dim)", min = 0, max = 2, initial = 1 },
            offset = { label = "background (0.8: gray page)", min = 0, max = 1, initial = 0 },
            tilt = { label = "gradient (left to right)", min = 0, max = 2, initial = 0 },
          },
        },
      ],

      models = [
        {
          url = "../models/mnist_softmax.onnx",
          interval_sec = 0.002,
          inputs = [{
            type = 'Voltages,
            taps = taps_of 0 (side * side),
            offset_mv = cone_dark_mv,
            scale = 255 / (cone_stroke_mv - cone_dark_mv),
          }],
          outputs = [{ type = 'InjectCurrent, taps = taps_of first_cone_digit 10, scale_uamps_per_square_cm = params.drive }],
        },
        {
          url = "../models/mnist_softmax.onnx",
          interval_sec = 0.002,
          inputs = [{
            type = 'Voltages,
            taps = taps_of first_bipolar (side * side),
            offset_mv = bipolar_dark_mv,
            scale = 255 / (bipolar_stroke_mv - bipolar_dark_mv),
          }],
          outputs = [{ type = 'InjectCurrent, taps = taps_of first_bipolar_digit 10, scale_uamps_per_square_cm = params.drive }],
        },
      ],
    },
}
