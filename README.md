# SpmmSum

昇腾 910B 上的 CSR 稀疏矩阵与稠密矩阵乘法。`versions/` 收录各版 Host、Kernel 和实现说明，共用源码的版本在各自 README 中给出链接。

| 版本 | 实现差异 |
| --- | --- |
| [基线](versions/baseline/) | 按行切分多核，乘积和每次累加均按输入类型保存 |
| [FP16 乘积、FP32 累加](versions/fp16-mul-fp32-acc/) | FP16 乘积逐项转为 FP32 累加，最后转回 FP16 |
| [预取](versions/prefetch/) | 保留 FP16 乘积和 FP32 累加，提前搬入下一条边的输入 |
| [预取加 FP32 运算](versions/prefetch-fp32-math/) | 双缓冲预取，FP16 输入提升到 FP32 后再乘法和累加 |
| [单核对照](versions/single-core/) | 固定启动一个 AIV 核，沿用 FP16 乘积、FP32 累加版的 Kernel |
| [评测全通过版](versions/all-tests-passed/) | 核间边界按 32B 对齐，批量搬入 CSR 数据，分组预取，使用 `Axpy` 累加 |

这些目录用于阅读和对比源码。编译需要把对应的 Host 和 Kernel 放回完整的 CANN 工程，配套使用 Tiling 头文件和 CMake 配置。
