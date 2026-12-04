# Closed-loop seizure control: an ONNX detector watches a network of
# realistic neurons and, when the network runs away into a seizure-like
# storm, switches on its inhibitory interneurons, the way responsive
# neurostimulators and closed-loop optogenetics (Krook-Magnuson et al. 2013)
# stop seizures.
#
# The network: 16 excitatory Hodgkin-Huxley cells in a ring, every one
# exciting every other through slow NMDA-like synapses (50 ms unbinding),
# and 4 inhibitory interneurons in the middle that inhibit all 16 through
# GABA receptors on a Cl- channel. The interneurons get no input from the
# network, only the stimulator's (think of optogenetically targeted PV
# basket cells).
#
# Normally the network idles: each excitatory cell gets its own sparse
# train of brief pulses (periods spread around `pulse_period`), so cells
# fire now and then, out of step, and the recurrent excitation they cause
# fades. When enough pulses happen to line up, the excitation outlasts
# them, every cell recruits the others, and the network locks into the
# storm, which lasts on its own.
#
# Live controls (no reload):
# - The `stimulate` canvas: one cell per excitatory neuron. Paint a few to
#   push the network into a seizure (Clear to stop painting current); its
#   `tonic drive` slider adds steady current to all 16, which makes
#   spontaneous seizures more (or less) likely.
# - "controller connected", a checkbox in the Models window. Ticked (the
#   start): detections stimulate the interneurons. Unticked: the detector
#   only watches, and a seizure goes on. Tick it again to stop it.
#
# The detector (models/seizure_detector.onnx, made by make_models.py): the
# line length of the excitatory cells' voltages (mean |dv| between runs,
# the feature responsive neurostimulators use), smoothed by a leaky
# integrator whose state the model feeds back to itself, against
# `threshold_mv`. A detection starts a burst of `stim_current` into the
# interneurons that decays over `burst_ms` once the alarm clears. The
# Models window shows its alarm whether or not it is connected.
let channels = import "../channels.ncl" in

let cation = { k = 0.5, na = 0.5, cl = 0.0, ca = 0.0 } in
let chloride = { k = 0.0, na = 0.0, cl = 1.0, ca = 0.0 } in
let ungated = fun ions => { ion_selectivity = ions, activation = null, inactivation = null } in

let hh_cell = fun radius => {
  segments = [{ id = 1, x = 0.0, y = 0.0, z = 0.0, r = radius, type = 1, parent = -1 }],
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
# membrane: 3e5 matches an HH cell's leak.
let receptor_of = fun ions g transmitter_name decay => {
  membrane_channel = { channel = ungated ions, siemens_per_square_cm = g },
  neurotransmitter_sensitivity = { transmitter = transmitter_name, concentration_at_half_max_molar = 3.0e-3, slope = 2000.0 },
  binding = { rise_sec = 1.0e-3, decay_sec = decay },
} in
# Synapses name segments by their place in the neuron's list (0 here).
let synapse = fun args => {
  pre_neuron = args.pre,
  pre_segment = 0,
  post_neuron = args.post,
  post_segment = 0,
  synapse_membranes = {
    cleft_solution = { k = 5.0e-3, na = 145.0e-3, cl = 110.0e-3, ca = 2.5e-3 },
    transmitter_concentrations = { glutamate_molar = 1.0e-4, gaba_molar = 1.0e-4 },
    presynaptic_pumps = [release args.transmitter],
    postsynaptic_receptors = [receptor_of args.ions args.g args.transmitter args.decay],
    surface_area_square_mm = 1.0e-6,
  },
} in

let n_excitatory = 16 in
let n_inhibitory = 4 in
let excitatory = std.array.range 0 n_excitatory in
let inhibitory = std.array.range 0 n_inhibitory in
let pi = 3.14159265 in
let soma = fun n => { neuron = n, segment = 1 } in
{
  params = {
    excitation
      | nb.Slider { min = 0, max = 10000 }
      | doc "Conductance of each excitatory-to-excitatory synapse (S/cm²): above about 2500 a few coincident spikes can ignite a storm that sustains itself, and the higher, the fewer it takes"
      | default = 3000,
    pulse_period
      | nb.Slider { min = 0.1, max = 3 }
      | doc "Mean seconds between one excitatory cell's background pulses (each cell's period is 0.6-1.4 times this)"
      | default = 0.5,
    threshold_mv
      | nb.Slider { min = 0, max = 10 }
      | doc "Smoothed line length (mean mV of change per model run) above which the detector raises its alarm"
      | default = 3,
    burst_ms
      | nb.Slider { min = 1, max = 500 }
      | doc "How long stimulation lingers after the alarm clears (decay time constant, ms), as a responsive stimulator's burst does; short bursts leave a few cells firing that rebuild the storm"
      | default = 100,
    stim_current
      | nb.Slider { min = 0, max = 200 }
      | doc "Current into each interneuron at full alarm (µA/cm²)"
      | default = 80,
  },

  scene | nb.Scene =
    # Cell i's background pulses: 2 ms of 80 µA/cm², with its own period
    # and phase, so the cells rarely fire together.
    let pulses = fun i =>
      let period = params.pulse_period * (0.6 + 0.8 * ((i * 7) % n_excitatory) / (n_excitatory - 1)) in
      let onset = period * ((i * 5) % n_excitatory) / n_excitatory in
      {
        envelope = { period_sec = period, onset_sec = onset, offset_sec = onset + 0.002 },
        current_shape = { type = 'SquareWave, on_current_uamps_per_square_cm = 80.0, off_current_uamps_per_square_cm = 0.0 },
      } in
    let e = fun i => i in
    let inh = fun j => n_excitatory + j in
    {
      neurons =
        std.array.map
          (fun i =>
            let angle = 2 * pi * i / n_excitatory in
            {
              neuron = hh_cell 25.0,
              location = { x_mm = 0.25 * std.number.cos angle, y_mm = 0.25 * std.number.sin angle, z_mm = 0.0 },
              stimulator_segments = [{ segment = 1, stimulator = pulses i }],
            })
          excitatory
        @ std.array.map
          (fun j =>
            let angle = 2 * pi * j / n_inhibitory + pi / 4 in
            {
              neuron = hh_cell 30.0,
              location = { x_mm = 0.08 * std.number.cos angle, y_mm = 0.08 * std.number.sin angle, z_mm = 0.1 },
              stimulator_segments = [],
            })
          inhibitory,

      synapses =
        std.array.flat_map
          (fun i => std.array.flat_map
            (fun k => if i == k then [] else [synapse {
              pre = e i, post = e k, transmitter = "Glutamate", ions = cation, g = params.excitation, decay = 50.0e-3,
            }])
            excitatory)
          excitatory
        @ std.array.flat_map
          (fun j => std.array.map
            (fun i => synapse { pre = inh j, post = e i, transmitter = "GABA", ions = chloride, g = 1500000, decay = 20.0e-3 })
            excitatory)
          inhibitory,

      canvases = [
        {
          name = "stimulate",
          width = 4,
          height = 4,
          taps = std.array.map (fun i => soma (e i)) excitatory,
          max_uamps_per_square_cm = 20,
          knobs = {
            offset = { label = "tonic drive (0.1 = 2 µA/cm²)", min = -0.1, max = 0.1, initial = 0 },
          },
        },
      ],

      models = [
        {
          url = "../models/seizure_detector.onnx",
          interval_sec = 0.0005,
          inputs = [
            # Measured from rest (about -92 mV), so the first run, when the
            # fed back previous voltages are still zeros, sees no jump. Line
            # length doesn't depend on the offset otherwise.
            { type = 'Voltages, taps = std.array.map (fun i => soma (e i)) excitatory, offset_mv = -92, scale = 1 },
            { type = 'Feedback, output = "v_next" },
            { type = 'Feedback, output = "ll" },
            { type = 'Feedback, output = "burst" },
            { type = 'Constant, values = [params.threshold_mv] },
            # Alarm sharpness (1/mV), and line-length smoothing per run
            # (0.5 ms): a 10 ms time constant.
            { type = 'Constant, values = [8.0] },
            { type = 'Constant, values = [0.95] },
            # The burst's decay per run: a `burst_ms` time constant.
            { type = 'Constant, values = [std.number.pow 2.718281828 (-0.5 / params.burst_ms)] },
            { type = 'Switch, label = "controller connected", initial = true },
          ],
          outputs = [
            { type = 'InjectCurrent, taps = std.array.map (fun j => soma (inh j)) inhibitory, scale_uamps_per_square_cm = params.stim_current },
            { type = 'Ignore },
            { type = 'Ignore },
            { type = 'Ignore },
            { type = 'Ignore },
          ],
        },
      ],
    },
}
