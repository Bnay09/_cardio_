# ESP32-S3 feasibility — authentic 2D-CNN and 648-D MLP

## Conclusion

**Both models can fit and run on a typical ESP32-S3 board for the supplied
beat-by-beat inference task.** The 648-D MLP has ample memory margin. The
2D-CNN is also feasible with the memory-efficient convolution/pooling kernels
provided here, but it has much greater compute cost and needs a real timing
measurement before a throughput or "real-time" claim is made.

This is a **compile-time/resource feasibility conclusion**, not a claim that the
firmware has already run on a board. All physical latency, RAM-high-water,
agreement, subset accuracy/recall, and power measurements remain
**[PENDING: COM6 capture]**.

## Target and software assumptions

- ESP32-S3 family: dual-core Xtensa LX7 up to 240 MHz, 512 KB on-chip SRAM,
  single-precision FPU. Actual module flash/PSRAM varies; verify the board.
- Common development modules have 4–16 MB external flash. The selected Arduino
  board/partition must provide enough application-image space.
- Arduino IDE sketches run at 240 MHz and use `Serial` at 115200 baud.
- These sketches use custom portable C/C++11 kernels, **not TensorFlow Lite
  Micro**. Consequently there is no TFLite Micro operator resolver to satisfy.
  Conv2D, ReLU, max pooling, average pooling, fully connected, FFT, log1p,
  bilinear resize, and normalization are implemented directly.
- PSRAM is **not required**. All activation workspaces are static internal-RAM
  arrays; external PSRAM timing would be a separate configuration.
- Inputs are the 2 × 324 MLII/V1 windows from the paper, sampled at 360 Hz:
  108 pre-R samples and 216 post-R samples.
- Class ordering matches the exporter and paper: three-class `N=0, S=1, V=2`;
  binary `N=0, abnormal(S+V)=1`. Truth/reference predictions are read from
  the exported DS2 header, not inferred or relabeled by the firmware.

## Architecture and exact payload estimates

The table is for the primary **three-class (N/S/V)** task. The folded CNN stores
176 BN biases rather than the original separate BN parameter tensors; hence
“FP32 payload” below is the firmware payload, not simply checkpoint file size.
Sizes are calculated from the array shapes in the authentic exporter and are
not measured from an ESP32 binary.

| Resource | 2D-CNN (STFT) | 648-D MLP |
|---|---:|---:|
| Architecture | 2×32×32 → Conv16/32/64/64 (3×3, BN folded, ReLU, pool) → GAP → 3 | 648 → 128 → 64 → 3, ReLU |
| Trainable parameters | 60,739 | 91,523 |
| Approximate MACs/beat | 3.244 million | 91,328 |
| FP32 weight/preprocess payload | 242,284 B (236.6 KiB) | 373,868 B (365.1 KiB) |
| INT8 weight/scale/bias/preprocess payload | 61,848 B (60.4 KiB) | 100,664 B (98.3 KiB) |
| FP32-only activation workspace | 35,600 B (34.8 KiB), includes STFT LUT | 3,372 B (3.3 KiB) |
| INT8-only activation workspace | 19,216 B (18.8 KiB), includes spectrogram + LUT | 3,444 B (3.4 KiB) |
| Static globals when FP32 and INT8 coexist | 43,792 B (42.8 KiB) | 4,212 B (4.1 KiB) |
| DS2 float32 subset (60 beats × 648 values) | 155,520 B (151.9 KiB) | 155,520 B (151.9 KiB) |
| Additional DS2 label/reference arrays | 720 B | 720 B |
| PSRAM needed | No | No |

The 2D-CNN also performs 34 radix-2 64-point FFTs per beat (2 leads × 17
frames), log-magnitude extraction, and two 33×17 → 32×32 bilinear resizes.
The MLP performs only the 648-value median-imputation/z-scaling preprocessing.

### What “workspace” means here

The `arena_bytes` value printed by each sketch is the sum of the mode's static
activation arrays; it is **not** a TFLite Micro arena and **not** total SRAM.
It excludes:

- the other quantization mode's coexisting scratch arrays;
- Arduino/ESP-IDF task stacks, heap metadata, and radio/USB buffers;
- the C stack (the STFT uses two 64-float FFT work arrays and the CNN uses a
  64-float GAP temporary);
- compiler/linker overhead and any future acquisition/QRS-detection code.

The exact full-firmware `.bss`, `.data`, `.rodata`, stack high-water, free heap,
and image size must come from the real Arduino build and on-device `SUMMARY`
lines. Weight arrays are `static const` data (normally linker read-only/flash
mapped), not allocated from the dynamic heap.

## FP32 practicality

FP32 is practical for both. The ESP32-S3 FPU supports single-precision
arithmetic, and the kernels use `float`/`sqrtf`/`log1pf`. FP32 weights consume
about four times the tensor bytes of INT8 and perform more expensive floating-
point MACs, but the MLP is small and the CNN's largest FP32 activation buffers
fit comfortably within internal SRAM. Whether CNN FP32 throughput is adequate
for the intended beat rate is **[PENDING: COM6 capture]**.

## INT8 practicality

INT8 is storage-practical and numerically implemented:

- per-output-channel symmetric INT8 weights;
- training-only calibrated symmetric activation scales;
- INT32 accumulators with float dequantization/bias and ReLU/output handling;
- no random calibration or test-set calibration.

INT8 reduces tensor storage by roughly 3.9× for the CNN and 3.7× for the MLP.
It is **not automatically faster** in these portable kernels: int8 products and
int32 accumulation are expressed in C/C++ and do not call ESP-DL/ESP32-S3 AI
vector instructions. The sketch stores FP32 and INT8 together for comparison,
so its application image does not realize the full “INT8-only” size reduction.
A production one-mode build can remove the other mode's weights and scratch
arrays.

The 2D-CNN's GAP stage uses float accumulation in both paths. Host kernel tests
validate the arithmetic; they do not validate physical-device timing.

## Can both models be stored/run together?

- The provided deployment is deliberately **two separate Arduino sketches in
  two folders**. Upload one at a time. One cannot flash two independent `.ino`
  applications to the same app slot and run both automatically.
- A combined application containing both models' FP32+INT8 payloads and one
  shared 60-beat DS2 subset would have roughly **1.09 MB of model/test payload
  before Arduino/ESP-IDF code** (about 0.46 MB for the CNN package and 0.63 MB
  for the MLP package). This can fit in many 4–16 MB modules, subject to the
  actual app-partition size and linker report; it is not asserted for every
  board.
- At runtime, the two model functions could share scratch buffers if invoked
  sequentially, but the current sketches each own their arrays. Simultaneous
  execution would need additional scheduling, memory partitioning, and timing
  validation. There is no dual-model live-ECG application in this deliverable.

## Hard real-time/system limitations

1. The 216-sample post-R region requires **600 ms of signal buffering after the
   supplied R peak** before preprocessing can begin. This is additional to
   `t_pre_us` and `t_inf_us`.
2. The sketches consume embedded, pre-segmented DS2 beats. They do not acquire
   ADC samples, detect QRS/R peaks, manage electrode faults, or implement a
   clinically validated alarm pipeline.
3. End-to-end beat latency, maximum sustainable heart rate, jitter, and energy
   per beat cannot be inferred from parameter counts. Collect at least three
   reset runs from the actual ESP32-S3 on COM6.
4. The 60-beat embedded subset is only a small on-device agreement/accuracy
   check. It does not replace the full DS2 evaluation or external validation.

## Validation status

Host-only checks already performed for this kit include:

- `HOST TEST PASS`, `INT8 KERNEL TEST PASS`;
- `STFT REGRESSION PASS` (maximum absolute error `3.99e-06`);
- `RANDOM INFERENCE REGRESSION PASS` (FP32 maximum error `1.19e-7` and exact
  INT8 logits in that test);
- host C++ syntax builds of both Arduino `.ino` sketches with full-shape
  generated-header stubs, and host execution through `BENCHMARK_DONE`;
- `DIRECT_EXPORT_TEST PASS` and synthetic analyzer integration in the earlier
  kit validation;
- synthetic binary/three-class MLP export-to-`.ino` control-flow integration,
  including binary 40/40 and three-class 60/60 FP32/INT8 host agreement on
  their temporary fixtures, plus a NaN-literal compile/run check. These are
  synthetic-data control-flow results, not paper accuracy results.

Those tests use host compilers and synthetic/random or stub data where noted.
They are **not authentic deployment-accuracy evidence and not ESP32-S3
measurements**. No Arduino IDE/ESP32 toolchain or physical board was available
in the Linux preparation sandbox, so an actual Arduino `.bin`, section map,
flash utilization, and COM6 capture were not produced here.
