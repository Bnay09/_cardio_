# Arduino IDE — 2D-CNN (STFT) ESP32-S3

Open `cnn2d_esp32s3.ino`. Keep `ecg_kernels.h` and the three generated headers
(`cnn2d_weights_fp32.h`, `cnn2d_weights_int8.h`, `ds2_embedded_beats.h`) in this
folder. Generate them with `export_weights.py`, then run
`python ../prepare_sketches.py --model cnn2d` from `esp32_com6_kit`.

The sketch runs FP32 and INT8 on the exported fixed DS2 subset and prints
`t_pre_us` (on-device STFT/normalization) and `t_inf_us` separately. It does not
contain or claim measured hardware results. See `../README.md` for board
settings, capture commands, memory feasibility, and limitations.
