# NCSreborn — the Intel Neural Compute Stick 1 under Windows, in 2026

**English** | [Français](README.fr.md)

[![CI](https://github.com/duan78/NCSreborn/actions/workflows/ci.yml/badge.svg)](https://github.com/duan78/NCSreborn/actions/workflows/ci.yml)
[![Windows 11](https://img.shields.io/badge/Windows-11%20tested-0078D6?logo=windows&logoColor=white)](#quick-start)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-377AB6?logo=python&logoColor=white)](#quick-start)
[![official OpenVINO 2020.3.2 engine](https://img.shields.io/badge/engine-OpenVINO%202020.3.2%20(official)-00C7FD?logo=intel&logoColor=white)](#why)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Give a 2017 Intel Movidius Neural Compute Stick (Myriad 2) a second life.** Run today's ONNX models on it — classification, faces, object detection —, a 15-million-parameter language model at 19 to 22 tokens/s, serve it behind an OpenAI-compatible API and a web page, try everything without the stick (a simulator), and check every number with scripts — from Python 3.12 under Windows, **with no driver to install and no administrator rights**; Docker Desktop runs the engine.

![The web page: three dragon stories written in one pass on the stick, 21 tokens/s combined](docs/images/demo.png)

*Real output, nothing retouched (30 November 2026): `ncs1 web` on the stick, three variants of one prompt, written together; the page says what the stick is doing.*

## Why

The "Intel Movidius Neural Compute Stick" (2017, **Myriad 2** chip) is no longer supported by Intel: its last engine, OpenVINO 2020.3, is no longer distributed and in practice only existed for Linux; the NCSDK is gone, and every `openvino` on PyPI has forgotten the Myriad 2. What officially remains: the Docker image `openvino/ubuntu18_runtime:2020.3.2` (the engine, its Myriad plugin, the firmware) — and the stick itself, which announces itself as a WinUSB device, so Windows drives it without installing anything.

This repository ties the three together: the stick to Windows, Windows to the engine, and the engine to today's models.

- **vision**: any ONNX model (opset 10 or later) with fixed shapes — convolutions, products, attention — with what the stick refuses (non-maximum suppression, top-k…) run on the PC, without writing a line;
- **language**: any llama2.c checkpoint — karpathy's TinyStories, from 260 K to 42 M parameters, or a model of your own trained on your corpus — writing on the stick, alone or in batches, under a decoding guide;
- **the service**: an OpenAI-compatible API and a web page, which follow the stick (unplugged, they say so; plugged back, they start again on their own);
- **without the stick**: `NCS1_MOCK=1` replaces the stick with a simulator (onnxruntime): enough to try, and to check on every push;
- **measurements**: every number in this document comes from a script in `bench/`, and the raw logs are in `results/`.

## Quick start

**You need** the stick on a USB port, Windows 10 or 11 (11 is the one that was tested), Python 3.10 or later (`py -3.12` was used), `git`, and Docker Desktop running: the engine runs in a Linux container and cannot run on Windows. Nothing else: no driver, no SDK, no Intel account.

```
git clone https://github.com/duan78/NCSreborn.git
cd NCSreborn
setup.cmd                          creates .venv, installs the package, builds the image (0.5 GB to download), runs the self-test
env.cmd                            opens a console in that environment
python -m ncs1 status              the stick must show "en etat bootloader"
python -m ncs1 llm "Once upon a time, there was a dragon"     TinyStories-15M writes a story, on the stick
python -m ncs1 faces photo.jpg     faces, on the stick
python -m ncs1 serve               the OpenAI-compatible API, on http://127.0.0.1:8472/v1
python -m ncs1 web                 the page, on http://127.0.0.1:8473
```

`setup.cmd` skips every step whose result already exists: it can be run again. Without installing (from the repository root): `py -3.12 -m pip install -e ".[convert,demo]"`, then `py -3.12 -m ncs1 build` once, and the commands above as `py -3.12 -m ncs1 …`. The messages of the commands are in French.

**Without the stick or Docker**, everything works the same on the simulator: `set NCS1_MOCK=1` (or `--device MOCK` on any command). It is also the only mode that runs under another system than Windows: the package imports everywhere, and the stick's modules load only when the stick is driven.

## What has been verified on the stick

Everything below was run on the stick, through this repository. Unless stated otherwise, on **30 November 2026**; the raw logs are in [`results/2026-11-30/`](results/2026-11-30/).

| Check | Result |
|---|---|
| `ncs1 selftest`: 67 small models, onnxruntime against the stick, and the decode-step network against a numpy reference | 66 exact (at most 0.12 % off the maximum), 4 expected refusals: **70 cases, 0 failure**, on the stick, on the engine's CPU and on the simulated stick — the simulated stick with numpy 1.26 as well as numpy 2.5 |
| `setup.cmd` from nothing, in a copy of the repository (Python 3.12.10, numpy 2.5.5, onnxruntime 1.32, no package installed) | environment created, package installed, image built, self-test: **70 cases, 0 failure** on the stick ([`results/2026-11-30/setup_depuis_rien.txt`](results/2026-11-30/setup_depuis_rien.txt)) |
| 12 torchvision ImageNet networks, on a noise and on three photos (`bench/catalog.py`) | same top-1 class as onnxruntime on all twelve and all three photos; cosine of the logits ≥ 0.9999 |
| YuNet (faces) and YOLOv8n (objects), three photos (`bench/catalog.py`) | same boxes as onnxruntime, within 0.3 pixel |
| LR-ASPP MobileNet v3 segmentation (320×320) *(28 November)* | same label as onnxruntime on 98.8 % of the pixels |
| 40 loads and unloads in one session *(28 November)* | no side effect |
| two models loaded together *(28 November)* | both exact, including after unloading one |
| `bench/llm_check.py`: the language model against the same network in floats | TinyStories-15M: 330 of 340 greedy tokens identical, perplexity 0.811 nats/token against 0.810 in floats, 19 to 22 tokens/s; 260K (grouped heads): 328 of 328, 34 tokens/s; 42M: 299 of 340, 13 tokens/s |
| `bench/server_check.py`: the OpenAI-compatible API, **with the official `openai` client** | 23 checks: routes, server-sent events, seeds, four requests at once, engine killed on the way (503, then back on its own in 12 s) |
| `bench/web_check.py`: the web page | 9 checks: page, health, presets, a streamed continuation, three variants of one prompt in one pass |
| `bench/endurance.py`: 30 minutes non stop, YuNet and the decode step, outputs compared with the first ones | 6,740 inferences and 21,568 steps, outputs identical from the first call to the last; the rate drops by a third at the fifth minute, when a second thirty-thread training job starts on the same processor (15:37) — not because of the stick |
| the engine starting the stick, at every session; the stick returns to its bootloader afterwards | yes, at every session; first network loaded in 1.5 to 2.4 s |

Measured rates on the stick (inference alone, engine side; the round trip from Windows adds about 4 ms):

| Network | Latency | Per second |
|---|---|---|
| YuNet, faces (320×320) *(28 November)* | 47 ms | 21 |
| MobileNet v3 small (224×224) *(28 November)* | 34 ms | 29 |
| ShuffleNet v2 ×0.5 (224×224) *(28 November)* | 34 ms | 29 |
| SqueezeNet 1.1 (224×224) *(28 November)* | 40 ms | 25 |
| MobileNet v2 (224×224) *(28 November)* | 54 ms | 18.5 |
| EfficientNet-B0 (224×224) *(28 November)* | 86 ms | 11.6 |
| YOLOv8n, 80 classes (224×224) *(28 November)* | 89 ms | 11.2 |
| ResNet-18 (224×224) *(28 November)* | 106 ms | 9.4 |
| ResNet-50 (224×224) *(28 November)* | 225 ms | 4.4 |
| TinyStories-15M, one decoding step (context 64) *(30 November, machine at rest)* | 38 ms | 26 steps |

The vision numbers are those of 28 November, on an idle machine. On 30 November two thirty-thread training jobs ran on the same processor (14:35–15:27 and 15:37–16:30): the same measurements there are 3 to 45 % slower (`results/2026-11-30/catalogue_vision.txt`). The language, anatomy and transport figures were taken in the only quiet window, 15:27–15:37.

Not verified: vision networks heavier than ResNet-50, other USB ports or hubs, another machine than this one, the stick being really unplugged and plugged back while a server serves it, and the `--show` (window) mode of `detect` and `faces`.

## How it works

```
             Windows                           Docker container (Linux)
  ┌────────────────────────────────────┐      ┌─────────────────────────────────────┐
  │  your Python program               │      │  OpenVINO 2020.3.2 engine           │
  │    from ncs1 import Engine         │      │    (Intel's official image)         │
  │      model = engine.load("resnet") │      │    Myriad plugin                    │
  │             │                      │      │           │ libusb                  │
  │             │  numpy arrays        │      │           ▼                          │
  │             ▼                      │      │  libusb_relay.so gateway            │
  │  client (Engine, Model) ◄── TCP ───┼──────┼──►           │ TCP (127.0.0.1)      │
  │             │                      │      │             │                       │
  │  relay (WinUSB) ◄─────────────────┼──────┼──────────────┘                       │
  │             │                      │      └─────────────────────────────────────┘
  └─────────────┼──────────────────────┘      the USB never leaves Windows: no device
                ▼                              is passed to the container
        the stick  (USB 03e7:2150 → 03e7:f63b)
```

- **Windows alone talks to the stick.** It announces itself as a WinUSB device, so Windows loads its generic driver by itself and an ordinary program can drive it (`ncs1/winusb.py`).
- **The relay** (`ncs1/relay.py`) performs for the engine, on the loopback, what a USB driver would do: list, open, read, write, close.
- **The gateway** (`ncs1/docker/libusb_relay.c`) stands in for `libusb` inside the engine and forwards its calls to the relay. An inference is some twenty round trips between the two: small writes are declared done as soon as they have left, which saves 4 ms per inference.
- **The engine** (`ncs1/docker/ncs_server.py`) compiles and runs the networks; **the client** (`ncs1/client.py`) drives it from Python and exchanges numpy arrays. The engine keeps a network's inputs from one inference to the next: a language model's memory no longer crosses Windows.
- **The converter** (`ncs1/onnx_to_ir.py`) translates a current ONNX model to the format this engine generation understands, and also writes the ONNX graph of what the stick computes — which is what the simulator plays (`ncs1/mock.py`).
- **The language model** (`ncs1/llm.py`) makes a llama2.c checkpoint write: the stick computes one decoding step at a constant cost, the PC keeps the token embedding and the classifier.
- **The service** (`ncs1/server.py`, `ncs1/web.py`): an OpenAI-compatible API and a page; both follow the stick.

The detailed protocols (USB, XLink, relay, exchange with the engine, and where the time of an inference goes) are described in [`docs/protocoles.md`](docs/protocoles.md); the behaviours of the 2020.3 engine and their workarounds, and the price of each kind of layer, in [`docs/moteur-2020.3.md`](docs/moteur-2020.3.md); the useful models (faces, objects), what they cost on the stick and how to use them, in [`docs/modeles.md`](docs/modeles.md); the language model, in [`docs/langage.md`](docs/langage.md). The documentation is in French.

## Command line

| Command | Effect |
|---|---|
| `ncs1 status` | the sticks plugged in and their state |
| `ncs1 devices` | what the engine sees |
| `ncs1 inspect M.onnx` | the model's operations, and those the stick refuses |
| `ncs1 convert M.onnx [folder]` | translates an ONNX model for the stick |
| `ncs1 check M.onnx` | translates, then compares the engine with onnxruntime on a random input |
| `ncs1 bench TARGET` | latency and rate (`--runs`, `--warmup`, `--pipeline`) |
| `ncs1 run TARGET --input x.npy` | one inference, outputs as `.npy` |
| `ncs1 classify photo.jpg --model M.onnx` | demo: classifies a photo (ImageNet model) |
| `ncs1 faces [IMAGE...]` | demo: faces and landmarks (YuNet), on images, the camera or a stream |
| `ncs1 detect [IMAGE...]` | demo: objects (YOLOv8n, 80 classes), on images, the camera or a stream |
| `ncs1 llm [MODEL] [START]` | demo: a language model (llama2.c) writes the rest of a text |
| `ncs1 serve [--port 8472]` | the OpenAI-compatible API, which follows the stick |
| `ncs1 web [--port 8473]` | the page in a browser, which follows the stick |
| `ncs1 selftest` | a battery of operations, onnxruntime against the engine |
| `ncs1 reset` | brings the stick back to its bootloader |
| `ncs1 build` | builds the engine's Docker image |

`--device CPU` runs any command on the engine's CPU, without the stick: handy to check a model. `--device MOCK` (or `NCS1_MOCK=1`) runs it on the simulated stick, without the stick or Docker. `TARGET` is a `.onnx` model or an already translated folder (`net.xml` and `net.bin`). `-v` adds the engine's log and the trace of inputs and outputs.

The stick accepts only one inference request at a time: `--pipeline` (and `requests` in Python) greater than 1 is accepted, with no gain.

A model with dynamic axes is converted by fixing the shape of its input: `ncs1 convert M.onnx --input-shape 1x3x320x256` (`name=1x3x320x256`, repeated, if there are several).

Without `--model`, `classify` exports MobileNet v3 small from torchvision once to `~/.ncs1/models` (needs `torch` and `torchvision`); any ImageNet classification ONNX model at 224×224 will do too. Without `--model`, `faces` downloads YuNet once (232 KB, MIT licence), and `detect` exports YOLOv8n once (needs the `ultralytics` package; its weights are under AGPL-3.0). `detect` and `faces` work without a window: on the given images, or on a stream (`--source`: camera number or video file), with `--save` to write the annotated video and `--show` to display it. See [`docs/modeles.md`](docs/modeles.md).

A complete example:

```
ncs1 check resnet18.onnx
ncs1 bench resnet18.onnx --runs 100
ncs1 classify dog.jpg --model mobilenet_v3_small.onnx
ncs1 faces portrait.jpg
ncs1 detect street.jpg --size 320
```

## From Python

```python
from ncs1 import Engine, convert

convert("resnet18.onnx", "resnet18")             # once per model
with Engine() as engine:                         # the stick plugged in, Docker running
    model = engine.load("resnet18")
    outputs, ms = model.infer({"input": image})  # numpy in, numpy out

    request = model.start({"input": image})       # without waiting for the result
    outputs, ms = model.wait(request)

    print(model.bench(runs=100))                 # measured on the engine side
```

The model is loaded once: each inference only pays the computation and the transfer. Several models can stay loaded together, within the stick's memory. `convert(m, input_shapes={"images": (1, 3, 320, 320)})` fixes the shape of a dynamic input. When a model does not fit entirely on the stick, `infer()` runs what is missing on the PC, with onnxruntime, and returns the whole model's outputs: `ms` then measures only the stick. `Engine(device="MOCK")` gives the simulated stick.

The language model, the API and the page: see [`docs/langage.md`](docs/langage.md).

```python
from ncs1 import Engine
from ncs1.llm import LLM, export, load_guide

export("stories15M.bin", "stories15m")              # once: the step network, translated for the stick
with Engine() as engine:
    lm = LLM(engine, "stories15m", tokenizer="tokenizer.bin")
    print(lm.generate("Once upon a time, there was a dragon"))                  # greedy: always the same
    print(lm.generate("Once upon a time", 80, temperature=0.8, top_k=40, seed=3))
    print(lm.generate_batch(["Once upon a time"] * 8, 80, 0.8))                 # eight stories in one pass
    print(lm.last)                                 # tokens, seconds, tokens/s, ms per step on the engine side
```

## A language model on the stick

```
ncs1 llm "Once upon a time, there was a dragon"            TinyStories-15M, fetched once (61 MB)
ncs1 llm "Once upon a time" --variants 4 --temperature 0.8  four continuations of one prompt, written in one pass
ncs1 llm tinystories260k "Once upon a time"                260 K parameters, grouped-query heads
ncs1 llm my-model.bin "The start of the text" --tokenizer tokenizer.bin --guide my_guide.py
ncs1 llm                                                 a session: + goes on, /t temperature, /s tokens, /q leaves
ncs1 serve --guide my_guide.py                          http://127.0.0.1:8472/v1/completions, /v1/chat/completions
ncs1 web --guide my_guide.py --presets topics.json       http://127.0.0.1:8473
```

```
> Once upon a time, there was a dragon. The dragon was big and green. He lived in a cave on a mountain. One day, the dragon was very hungry.
He wanted to eat something yummy. So, he went to the forest to find some food.
  [54 jetons en 2.9 s : 18.8 jetons/s, 39 ms par pas cote moteur]
```

**How.** The stick computes one decoding step at a constant cost. The token embedding and the classifier, two tables of 32,000 rows, stay on the PC. The memory of the conversation stays in the engine's container: at each token, the stick's network receives the keys and values of the previous token (7 KB) and returns those of the current one; the 442 KB of the memory no longer come back through Windows. A decoding guide (a Python file of yours: what each candidate token has against it) has its say before the draw; the same file serves on the Coral stick. The measurements, the method and the limits: [`docs/langage.md`](docs/langage.md).

## Supported models

Any **ONNX** model (opset 10 or later) with fixed shapes — or whose shapes are fixed — built with the following operations, by far the most common in classification, detection and pose networks:

- **Convolution** (including grouped and depthwise, dilated), **MaxPool**, **AveragePool**, global pooling;
- **ReLU**, **LeakyReLU**, **PReLU**, **Clip** (ReLU6), **HardSigmoid**, **HardSwish**, **Sigmoid**, **Tanh**, **ELU**, **Sqrt**, **Exp**, **Log**;
- **Add**, **Sub**, **Mul**, **Div**, **Sum**, **Mean**, **Gemm**, **MatMul**, **Concat**, **Split**, **Softmax**, **Flatten**, **Reshape**, **Transpose**, **Squeeze**, **Unsqueeze**;
- **MatMul** of two computed tensors, by batch: `[B, N, K]` by `[B, K, M]`, both with the same batch — a transformer's attention;
- **BatchNormalization** (folded into the weights of the convolution before it);
- **Pad** (zeros) and **Slice**/**Gather** with constant parameters, **ReduceMean/Max/Min/Sum**, **Tile**, **Upsample**, **Resize**: nearest neighbour with any rounding rule, linear on all of ONNX's grids (half-pixel, PyTorch, `align_corners`, asymmetric).

Everything that depends only on constants or shapes — `Shape`, `Gather`, `Concat`, `Cast`, `Range` computations… — is evaluated once at conversion: models exported from PyTorch or TensorFlow have dozens of these nodes, which disappear. A typical conversion takes less than a second.

**The post-processing goes to the PC.** The operations the stick refuses — `NonMaxSuppression`, `TopK`, `ArgMax`, `Where`… — and everything that depends on them are written apart (`host.onnx`) and run on the PC by onnxruntime, the stick returning the intermediate tensors. That is what makes a YOLO usable as is. The cut is accepted only if that share is light (at most 2 % of the multiplications): an operation refused at the heart of a network gets the whole model refused.

Three details of the 2020.3 engine and of its Myriad plugin are corrected at conversion, without asking: its resize places its samples on its own grid (and rounds nearest neighbour its own way), so the translation substitutes two exact matrix products everywhere the engine's layer does not fit (it fits for an integer upscaling in nearest neighbour); its plugin gets averages wrong when the padding counts in the division, so the translation excludes the padding then corrects the result; and a 1×1 convolution with very few output channels only writes part of its result on the stick, so the translation replaces it with a matrix product — five times faster, by the way.

`ncs1 inspect` says at once what a model contains and what the stick will refuse.

### Limits, honestly

- **The stick computes in FP16.** The weights are converted to half precision: count on up to 1 % deviation on the outputs of a deep network, with no class change in practice.
- **Every inference pays a fixed cost, 9 to 10 ms** on an idle machine (12 to 25 when thirty threads occupy the processor): some twenty round trips between the engine and the stick, at 0.75 ms each — Docker Desktop's path. It is neither computation nor USB; a small or fast network is mostly made of it, and that figure changes with the machine and WSL 2's networking mode.
- **What costs next is products** (0.08 ms for 288×288), especially *by batch* (six times more at a small batch); elementwise operations are given. Depthwise layers cost more than a dense convolution twice their size: few layers, dense, a moderate resolution (see [`docs/modeles.md`](docs/modeles.md)).
- **Not supported**: what is refused at the heart of a network — deconvolutions, shapes that stay dynamic; local response normalization (`LRN`, rare today: AlexNet, the original GoogLeNet), which the stick computes wrong; the antialiased linear `Resize` when downsizing (PyTorch and onnxruntime do not give the same value, the conversion refuses rather than choose).
- **One inference request at a time**, and one processor on the stick: the rate is the inverse of the latency.
- **No per-layer timing**: this engine provides none, neither on the stick nor on its CPU. `ncs1 bench` gives the overall durations, `bench/anatomy.py` the price of each kind of layer.
- **The stick's memory limits the size of the networks.** ResNet-50 (25 million parameters) fits, and so do the 27 million layer weights of TinyStories-42M; nothing bigger was tried.
- **The language model stays small and slow.** 19 to 22 tokens per second for 15 million parameters, 13 for 42 M, on a model that continues a text without conversing; several texts at once gain at most two and a half times (54 tokens/s combined over sixteen), because the stick's computation grows by about 15 ms per text.
- **A recent PC processor beats it by far.** On the machine used for these tests, onnxruntime runs YuNet in 6 to 8 ms, against 47 ms on the stick. The stick's interest lies elsewhere: a USB coprocessor (10 W at most, by its descriptor) that computes apart, without loading the processor, for continuous presence or detection — and the pleasure of bringing hardware back to life.

## Troubleshooting

- **"Débrancher et rebrancher la clé, puis relancer"** (unplug the stick, plug it back, start again): the engine could not start the stick (a state left by a program that ended badly). `ncs1 reset` brings it back to its bootloader; if it no longer answers at all (`ncs1 status` says so), unplug it and plug it back. Restarting the port from an administrator terminal does the job too: `pnputil /restart-device "USB\VID_03E7&PID_2150\03E72150"`.
- **"Failed to allocate graph: NC_ERROR"**: the stick has no memory left for this network, or a network loaded just before left it in a bad state. The session gives control back when it ends and the next one starts from a fresh stick; try a lighter model.
- **`status` says "firmware en cours"**: a program has just left the stick in that state. Nothing to do: an `Engine` session brings it back to the bootloader by itself before starting, and `ncs1 reset` does it by hand.
- **The engine does not start**: is Docker Desktop running, the image built (`ncs1 build`)? Without the stick, `devices` lists only `CPU`. After updating the repository, rebuild the image: the client and the engine's server go together.
- **"Accès refusé"** (access denied) when talking to the stick: another program (or an `Engine` session) already holds it. Close the other program — one process at a time on the stick, the scripts of `bench/` included.
- **A server (`ncs1 serve`, `ncs1 web`) no longer answers**: has the stick been unplugged? `/health` says so; plugged back, the server starts again on it by itself.

## What this repository does not contain

- **The inference engine**: it comes from the official Docker image `openvino/ubuntu18_runtime:2020.3.2`, downloaded by `ncs1 build`.
- **Models**: the test networks (torchvision) are not distributed with this repository; `ncs1 classify` exports its own on demand, `ncs1 faces` downloads YuNet (MIT licence), `ncs1 detect` exports YOLOv8n (weights under AGPL-3.0), `ncs1 llm` fetches TinyStories (MIT) and llama2.c's vocabulary.

## Repository map

| File | Role |
|---|---|
| `README.md`, `README.fr.md`, `setup.cmd`, `env.cmd`, `env.sh` | this document in two languages, the installation, the working environment |
| `ncs1/winusb.py`, `ncs1/usbproto.py`, `ncs1/relay.py` | WinUSB access without a dependency; the relay's protocol; the relay on the loopback |
| `ncs1/xlink.py`, `ncs1/device.py` | direct dialogue with the firmware (probe, restart); the stick's state, firmware start |
| `ncs1/rpc.py`, `ncs1/client.py` | exchange of messages and tensors; `Engine` and `Model` |
| `ncs1/ir.py`, `ncs1/onnx_fold.py`, `ncs1/onnx_to_ir.py` | writing the IR v10 format; evaluating constant computations; the ONNX → IR translation and the cut to the PC |
| `ncs1/mock.py` | the simulated stick: onnxruntime plays the stick's graph, inputs and outputs in half precision |
| `ncs1/vision.py`, `ncs1/apps.py` | decodings and drawing on the PC (non-maximum suppression, YuNet, YOLO); the `detect` and `faces` demos |
| `ncs1/llm.py` | language model: llama2.c checkpoint, decode-step network written in ONNX, batches, decoding guide |
| `ncs1/server.py`, `ncs1/web.py`, `ncs1/data/web.html` | the OpenAI-compatible API and the page, which follow the stick |
| `ncs1/selftest.py`, `ncs1/cli.py` | the self-test (70 cases); the command line |
| `ncs1/docker/` | engine image: `Dockerfile`, gateway `libusb_relay.c`, server `ncs_server.py` |
| `ncs1/firmware/usb-ma2450.mvcmd` | the stick's Myriad 2 firmware (1.8 MB), an Intel binary taken from the official image |
| `ncs1/data/` | ImageNet and COCO class names; the web page |
| `examples/` | a decoding guide (`guide_basic.py`: not the same word twice, not the same sentence twice) and presets for the page |
| `bench/` | `anatomy.py` (the price of each kind of layer), `transport.py` (where the time goes), `llm_check.py`, `catalog.py`, `endurance.py`, `server_check.py`, `web_check.py` |
| `results/` | the raw logs of the measurements |
| `docs/` | protocols, the 2020.3 engine, models, language; the screenshot |
| `.github/` | what needs no stick, checked on every push; the issue forms |

Official sources everything is taken from: Docker image `openvino/ubuntu18_runtime:2020.3.2` (engine, plugin, firmware); USB and XLink protocols in the sources of OpenVINO 2020.3.2.

## Roadmap

1. **Anticipated reads** in the gateway: an inference's ten reads cannot be removed, but their request can leave before the engine asks for them (about 5 ms per inference).
2. **The Windows ↔ container path**: 0.75 ms round trip with Docker Desktop; another route, or WSL 2's mirrored networking, might reduce it — to be measured, without imposing anything on the machine.
3. **Pose and hand** (MediaPipe), segmentation: the candidates of [`docs/modeles.md`](docs/modeles.md), to try and to decode.
4. **Bigger in language**: the 42 M runs; karpathy's next ones (110 M) remain to be tried.
5. **Another machine**: every figure here was measured on a single one; an issue with your measurements helps more than a star.

## Contributing

- **You ran it elsewhere** — another PC, another stick, another model? An issue with what you measured helps more than a star.
- **What needs no stick is checked on every push**: `.github/workflows/ci.yml` runs, under Linux and under Windows, the self-test on the simulated stick, the language model against its reference, the server (with OpenAI's official client), the page and YuNet; under Linux, where Docker is available, the image is built and the real engine passes the self-test on its CPU. The workflow ran on GitHub on 30 November 2026, on both systems: everything passed there.
- **What needs the stick** is measured by the scripts of `bench/`, one process at a time; their logs are in `results/`.
- **The USB path** (`ncs1/winusb.py`, the gateway) is delicate: a change is tested between two loads, never during the stick's start-up.
- Questions, results, ideas: the repository's [Discussions](https://github.com/duan78/NCSreborn/discussions).

## License

The code of this repository is under the MIT licence (see [LICENSE](LICENSE)). The stick's firmware, `ncs1/firmware/usb-ma2450.mvcmd`, is not: it is an Intel binary, distributed here as it stands in the official Docker image `openvino/ubuntu18_runtime:2020.3.2`, and it keeps its own rights. The models that the commands fetch or export keep their licences too (TinyStories and llama2.c: MIT; YuNet: MIT; the YOLOv8 weights: AGPL-3.0).
