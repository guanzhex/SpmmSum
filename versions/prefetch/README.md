# 预取

- [Host](../fp16-mul-fp32-acc/op_host/spmm_sum.cpp) 可使用 FP16 乘积、FP32 累加版的启动逻辑。
- [Kernel](op_kernel/spmm_sum.cpp) 使用双缓冲，在取出当前边的输入前，先发起下一条边的输入搬运。

FP16 路径沿用 FP16 乘积、FP32 累加的计算方式。
