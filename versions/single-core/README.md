# 单核对照

- [Host](op_host/spmm_sum.cpp) 通过 `SetBlockDim(1)` 固定启动一个 AIV 核。
- [Kernel](../fp16-mul-fp32-acc/op_kernel/spmm_sum.cpp) 与 FP16 乘积、FP32 累加版共用，已与原单核压缩包中的内核源码逐字节核对。

此版本可与 FP16 乘积、FP32 累加多核版对照启动核数的差异。
