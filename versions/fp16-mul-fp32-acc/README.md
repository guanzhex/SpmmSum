# FP16 乘积、FP32 累加

- [Host](op_host/spmm_sum.cpp) 按输出行数和可用 AIV 核数决定启动核数。
- [Kernel](op_kernel/spmm_sum.cpp) 对 FP16 输入先生成 FP16 乘积，再把乘积转成 FP32，沿 CSR 顺序累加，最后将结果一次舍入回 FP16。FP32 输入使用独立的 FP32 乘法和加法。
