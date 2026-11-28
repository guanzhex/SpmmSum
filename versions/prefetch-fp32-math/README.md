# 预取加 FP32 运算

- [Host](../fp16-mul-fp32-acc/op_host/spmm_sum.cpp) 可使用 FP16 乘积、FP32 累加版的启动逻辑。
- [Kernel](op_kernel/spmm_sum.cpp) 保留双缓冲预取。FP16 特征和权重先转成 FP32，再用 FP32 做乘法和累加，最后把结果舍入到 FP16。
