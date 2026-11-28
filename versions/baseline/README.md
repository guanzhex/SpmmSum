# 基线

- [Host](op_host/spmm_sum.cpp) 从 CSR 行指针和稠密矩阵推导输出形状，启动 `min(输出行数, 可用 AIV 核数)` 个核。
- [Kernel](op_kernel/spmm_sum.cpp) 以 `r + rowptr[r]` 估算前 `r` 行的工作量，按行切分，每次处理最多 256 个连续特征。

乘积和每次累加都以输入类型保存，累加顺序与 CSR 中非零元素的顺序一致。空行输出为零。
