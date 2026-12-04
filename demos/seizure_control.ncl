# Closed-loop seizure control: an ONNX detector watches a network of
# realistic neurons and switches on its inhibitory interneurons when the
# network runs away, the way responsive neurostimulators and closed-loop
# optogenetics (Krook-Magnuson et al. 2013) stop seizures.
#
# Two identical networks stand side by side. Each has 16 excitatory
# Hodgkin-Huxley cells, every one exciting every other through slow
# NMDA-like synapses (50 ms unbinding), and 4 inhibitory interneurons that
# inhibit all 16 through GABA receptors on a Cl- channel. The interneurons
# get no input from the network, only the stimulator's (think of
# optogenetically targeted PV basket cells), so on their own they stay
# silent. Recurrent excitation makes each network bistable: quiet, or every
# cell firing and keeping the others firing, a seizure-like state that
# lasts on its own.
#
# Every `kick_period` seconds the same brief "interictal" pulse hits four
# excitatory cells of both networks; strong enough recurrent excitation
# (`excitation`) lets it ignite the runaway state.
#
# Each network has its own detector (models/seizure_detector.onnx, made by
# make_models.py): the line length of its excitatory cells' voltages (mean
# |dv| between runs, the feature responsive neurostimulators use), smoothed
# by a leaky integrator whose state the model feeds back to itself, against
# `threshold_mv`. A detection starts a burst of stimulation that decays over
# `burst_ms` once the alarm clears. The left detector only watches (its
# alarm shows in the Models window); the right one, while `closed_loop` is
# 1, drives `stim_current` into its interneurons, which silence the
# runaway.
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
let per_network = n_excitatory + n_inhibitory in
let excitatory = std.array.range 0 n_excitatory in
let inhibitory = std.array.range 0 n_inhibitory in
let kicked = std.array.range 0 4 in
let pi = 3.14159265 in
{
  params = {
    excitation
      | nb.Slider { min = 0, max = 100000 }
      | doc "Conductance of each excitatory-to-excitatory synapse (S/cm²); high enough and a kick ignites a self-sustaining storm"
      | default = 30000,
    kick_period
      | nb.Slider { min = 0.2, max = 3 }
      | doc "Seconds between interictal kicks"
      | default = 1,
    closed_loop
      | nb.Slider { min = 0, max = 1 }
      | doc "1: the right network's detector stimulates its interneurons; 0: it only watches"
      | default = 1,
    threshold_mv
      | nb.Slider { min = 0, max = 10 }
      | doc "Smoothed line length (mean mV of change per model run) above which the detector raises its alarm; a quiet network sits near 0.3, a storm at 5-20"
      | default = 1,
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
    let kick = {
      envelope = { period_sec = params.kick_period, onset_sec = 0.1, offset_sec = 0.103 },
      current_shape = { type = 'SquareWave, on_current_uamps_per_square_cm = 150.0, off_current_uamps_per_square_cm = 0.0 },
    } in
    let network_neurons = fun x0 =>
      std.array.map
        (fun i =>
          let angle = 2 * pi * i / n_excitatory in
          {
            neuron = hh_cell 25.0,
            location = { x_mm = x0 + 0.25 * std.number.cos angle, y_mm = 0.25 * std.number.sin angle, z_mm = 0.0 },
            stimulator_segments = if i < 4 then [{ segment = 1, stimulator = kick }] else [],
          })
        excitatory
      @ std.array.map
        (fun j =>
          let angle = 2 * pi * j / n_inhibitory + pi / 4 in
          {
            neuron = hh_cell 30.0,
            location = { x_mm = x0 + 0.08 * std.number.cos angle, y_mm = 0.08 * std.number.sin angle, z_mm = 0.1 },
            stimulator_segments = [],
          })
        inhibitory in
    let network_synapses = fun base =>
      let e = fun i => base + i in
      let inh = fun j => base + n_excitatory + j in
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
        inhibitory in
    let detector = fun base enabled => {
      url = "../models/seizure_detector.onnx",
      interval_sec = 0.0005,
      inputs = [
        # Measured from rest (about -92 mV), so the first run, when the fed
        # back previous voltages are still zeros, sees no jump. Line length
        # doesn't depend on the offset otherwise.
        { type = 'Voltages, taps = std.array.map (fun i => { neuron = base + i, segment = 1 }) excitatory, offset_mv = -92, scale = 1 },
        { type = 'Feedback, output = "v_next" },
        { type = 'Feedback, output = "ll" },
        { type = 'Feedback, output = "burst" },
        { type = 'Constant, values = [params.threshold_mv] },
        # Alarm sharpness (1/mV), and line-length smoothing per run (0.5 ms):
        # a 10 ms time constant.
        { type = 'Constant, values = [8.0] },
        { type = 'Constant, values = [0.95] },
        # The burst's decay per run: a `burst_ms` time constant.
        { type = 'Constant, values = [std.number.pow 2.718281828 (-0.5 / params.burst_ms)] },
        { type = 'Constant, values = [enabled] },
      ],
      outputs = [
        {
          type = 'InjectCurrent,
          taps = std.array.map (fun j => { neuron = base + n_excitatory + j, segment = 1 }) inhibitory,
          scale_uamps_per_square_cm = params.stim_current,
        },
        { type = 'Ignore },
        { type = 'Ignore },
        { type = 'Ignore },
        { type = 'Ignore },
      ],
    } in
    {
      # Left: the detector only watches. Right: closed loop.
      neurons = network_neurons (-0.45) @ network_neurons 0.45,
      synapses = network_synapses 0 @ network_synapses per_network,
      models = [detector 0 0, detector per_network params.closed_loop],
    },
}
