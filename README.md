# nb-lib

The NeuronBench model library, written in [Nickel](https://nickel-lang.org).

Every file evaluates with the `nb` prelude in scope. The prelude provides
the scene schema as contracts (`nb.Scene`, `nb.Neuron`, `nb.Membrane`,
`nb.Channel`, `nb.Synapse`, ...) generated from `src/serialize.rs`, plus
helpers:

- `nb.Slider { min, max }` marks a numeric `params` field as a UI slider.
- `nb.Nullable C` accepts `null` or a `C`.
- `nb.Tagged { A = {...}, B = {...} }` checks `{ type = 'A, ... }` records.

A scene file is either a `nb.Scene` value or a record `{ params, scene }`.
Fields of `params` that carry a `default` can be overridden live from the
simulator UI; `scene` is re-evaluated on every change.

Watch out for Nickel's recursive record scoping: inside `{ neuron = neuron }`
the right-hand `neuron` refers to the field itself, not an outer `let`. Use
a different name for the binding.

Files import each other by relative path, and can be imported from anywhere
by URL once this repository is published, for example
`import "https://raw.githubusercontent.com/neuronbench/nb-lib/main/channels.ncl"`.

## Checking the library

`check/` is a small Rust crate whose tests link and fully evaluate every
`.ncl` file here against the prelude contracts. It expects `nb-nickel`
checked out as a sibling directory.

    cd check && cargo test

## Running a scene

With nb-sim checked out as a sibling, it loads `../nb-lib/scene.ncl` by
default:

    cargo run --bin bevy
    NB_SCENE=../nb-lib/demos/refractory.ncl cargo run --bin bevy
    NB_SCENE=../nb-lib/demos/onnx_clamp.ncl cargo run --bin bevy
    NB_SCENE=../nb-lib/demos/onnx_digits.ncl cargo run --bin bevy
    NB_SCENE=../nb-lib/demos/onnx_mnist.ncl cargo run --bin bevy
    NB_SCENE=../nb-lib/demos/onnx_mnist_neurons.ncl cargo run --release --bin bevy
    NB_SCENE=../nb-lib/demos/retina_cnn.ncl cargo run --release --bin bevy
    NB_SCENE=../nb-lib/demos/seizure_control.ncl cargo run --release --bin bevy
    NB_SCENE=../nb-lib/demos/twin_fit.ncl cargo run --release --bin bevy
    NB_SCENE=../nb-lib/demos/thalamic_gate.ncl cargo run --release --bin bevy
    NB_STEPS_PER_FRAME=1000 NB_SCENE=../nb-lib/demos/digits_transfer.ncl cargo run --release --bin bevy
    NB_SIM_DT=1e-5 NB_SIM_BACKEND=cpu NB_SCENE=../nb-lib/demos/stdp_pairing.ncl cargo run --release --bin bevy

`onnx_clamp.ncl` couples an ONNX model (`models/voltage_clamp.onnx`) to the
simulation. Scenes list models under `scene.models`, binding each graph
input to voltages, time or constants and each output to injected current.
Regenerate the models with
`uv run --with onnx --with numpy python -I models/make_models.py`.

`onnx_digits.ncl` runs a small digit classifier (`models/digits_mlp.onnx`,
trained on scikit-learn's 8x8 digits) and injects each class probability
into one of ten neurons, so the neuron for the recognized digit fires.
Retrain with
`uv run --with onnx --with numpy --with scikit-learn python -I models/make_digits.py`.

`onnx_mnist.ncl` does the same with the ONNX model zoo's MNIST CNN
(`models/mnist-12.onnx`, MIT license, from
https://github.com/onnx/models) on 28x28 digits written as ASCII art: twenty
MNIST test images, or your own drawing in the demo file. Regenerate the
Softmax-wrapped model and the samples with
`uv run --with onnx --with numpy python -I models/make_mnist.py`
(it downloads the MNIST test set, about 1.6 MB, once).

`onnx_mnist_neurons.ncl` wires the same CNN into neurons at both ends and
in the middle. Its input is a 28x28 retina of passive pixel cells that you
paint in the `retina` canvas window (left-drag raises a cell's current,
right-drag lowers it); the model samples their voltages each run. One
channel of its last pooling layer drives the dendrite tips of each of four
Allen Institute cells through `hidden` taps, and the class probabilities
drive ten more. It has about 2,600 segments, so run it with `--release`.

`retina_cnn.ncl` puts a graded biological retina in front of the CNN:
cones that hyperpolarize with light, horizontal cells whose feedback forms
the receptive-field surround, sign-inverting ON bipolars and spiking ON
ganglion cells. One copy of the CNN reads the cones and another the
bipolars, each driving a row of ten digit cells. The canvas window's
live `brightness`, `background` and `gradient` sliders, and the `feedback`
parameter, show where the retina's preprocessing helps the CNN (a dim
digit under a shadow) and where it hurts (a bright gray field saturates
the bipolars).

`seizure_control.ncl` puts an ONNX detector in closed loop with a recurrent
network of Hodgkin-Huxley cells. Sparse background pulses keep it idling at
about 2 Hz a cell until enough of them line up to ignite a storm that
sustains itself (after about 3 s of simulated time). `models/seizure_detector.onnx`
(made by `make_models.py`) computes the line length of the excitatory cells'
voltages, keeps its smoothing and burst state through `Feedback` inputs, and
on detection drives a burst of current into the interneurons, which stops
the storm. Paint the `stimulate` canvas to start a seizure by hand; untick
"controller connected" in the Models window to disconnect the detector (the
storm then goes on) and tick it to reconnect. A `Switch` or `Slider` model
input like that one is read live on every run, without reloading the scene.

`twin_fit.ncl` fits a digital twin live: `models/twin_fit.onnx` (made by
`make_twin_fit.py`, which needs scikit-learn) watches one Hodgkin-Huxley
cell whose Na and K densities are hidden behind sliders, and sets a second
cell's densities (`ScaleConductance`) to its running estimate of them, an
MLP trained on simulated cells reading running averages of the voltage. A
third cell keeps the default densities, for comparison.

`thalamic_gate.ncl` puts a thalamic relay (784 cells with the new
`thalamocortical` channels, including a T-type Ca2+ channel) between an
MNIST digit and cortex, where the MNIST CNN reads it. A brain-state model
(`models/brain_state.onnx`) turns one live `arousal` slider into
neuromodulation: awake, it closes the relay cells' K+ leak and silences a
reticular cell's rhythmic inhibition, so the digit is relayed faithfully;
asleep, the relay cells burst on the reticular rhythm and the CNN sees the
digit only in flashes.

`neurons/allen_656411100.ncl` is a human cortical neuron from the Allen
Cell Types Database (specimen 656411100,
`neurons/swc/H17.03.010.11.13.01_656411100_m.swc`), decimated to 132 of its
1497 points with every branch point and tip kept. Regenerate it, or
decimate another SWC, with
`python3 -I neurons/decimate_swc.py neurons/swc/<cell>.swc neurons/<name>.ncl [fraction]`.

`digits_transfer.ncl` is transfer learning from an ANN to realistic
neurons: `models/digits_binary.onnx` (made by `make_digits_binary.py`,
which needs scikit-learn) reads 8x8 digits with 32 binary hidden units,
and a twin with one layer of cells per ANN layer (plus an inhibitory
partner per cell, for the negative weights) learns from the ANN's hidden
code and answer as target firing rates, by the ReSuMe spike-timing rule.
After 9 passes over 300 images the cells alone name 91 of 100 held-out
digits (the ANN: 98). The file's header has the measurements, how to test,
and what a traveling wave of inhibition (`wave`) does to learning.

`plasticity.ncl` builds glutamatergic synapses that learn from calcium:
AMPA receptors (the plastic part), NMDA receptors with Mg2+ block and slow
unbinding, spine voltage-gated calcium channels, a spine calcium pool, and
the Graupner–Brunel calcium-threshold rule. `demos/stdp_pairing.ncl` pairs
two presynaptic cells with one postsynaptic cell: the synapse whose spikes
precede the postsynaptic spike strengthens, the one whose spikes follow it
weakens. nb-sim logs each plastic synapse's calcium peaks and efficacy on
the CPU backend (`NB_SIM_BACKEND=cpu`); the GPU backend doesn't read
synapse state back yet. `NB_SIM_DT=1e-5` (20x the default step) makes the
demo learn in seconds.
