# Arduino IDE — 648-D MLP ESP32-S3

Open `mlp_esp32s3.ino`. Keep `ecg_kernels.h` and the three generated headers
(`mlp_weights_fp32.h`, `mlp_weights_int8.h`, `ds2_embedded_beats.h`) in this
folder. Generate them with `export_weights.py`, then run
`python ../prepare_sketches.py --model mlp` from `esp32_com6_kit`.

The sketch runs FP32 and INT8 on the exported fixed DS2 subset and prints
`t_pre_us` (median imputation + z-scaling) and `t_inf_us` separately. It does not
contain or claim measured hardware results. See `../README.md` for board
settings, capture commands, memory feasibility, and limitations.
