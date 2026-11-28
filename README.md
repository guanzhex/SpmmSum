# SpmmSum

在昇腾 910B 上计算 CSR 稀疏矩阵与稠密特征矩阵的乘积。题面输入为 `rowptr[M+1]`（int64）、`col[E]`（int32）、`value[E]` 和 `mat[N,K]`。输出为 `out[M,K]`，与 `value`、`mat` 同为 FP32 或 FP16。为对齐 `torch_sparse` CSR 参考源码的运算语义，每个乘积和每次累加都以输入类型保存。

## 项目目录

| 路径 | 内容 |
| --- | --- |
| [`op_host/`](op_host/) | 算子注册、形状推导和 AIV 启动配置 |
| [`op_kernel/`](op_kernel/) | 默认构建的 SpmmSum 内核 |
| [`smoke/`](smoke/) | 真机冒烟测试源码 |
| [`experiments/`](experiments/) | 实验版本和单核对照源码 |

## 实验版本

- [FP16 乘积、FP32 累加](experiments/SpmmSum_fp16_mul_fp32_acc/code/) 有独立的 CMake 工程，可以对该目录运行下面的构建命令。
- [预取](experiments/SpmmSum_prefetch/op_kernel/spmm_sum.cpp) 和 [预取加 FP32 运算](experiments/SpmmSum_prefetch_fp32_math/op_kernel/spmm_sum.cpp) 各保存一份实验内核源码。
- [单核对照](experiments/SpmmSum_single_core/op_host/spmm_sum.cpp) 保存固定单核启动的 Host 源码，供性能对照。

## 先手算一行

题面样例的 `rowptr = [0, 2, 3]`，所以第 0 行遍历索引 `p=0,1`，第 1 行遍历 `p=2`。若 `col = [0, 1, 2]`、`value = [1, 2, 3]`、`mat = [[1, 2], [3, 4], [5, 6]]`，则

```text
out[0, :] = 1 × [1, 2] + 2 × [3, 4] = [ 7, 10]
out[1, :] = 3 × [5, 6]               = [15, 18]
```

试把行指针改成 `[0, 2, 2, 3]`。中间一行的起止指针相同，乘加循环执行零次，所以输出变成 `[[7, 10], [0, 0], [15, 18]]`。代码里的 `Duplicate` 在每个分块开始时将累加器置零。

## 沿着代码读一遍

1. [Host](op_host/spmm_sum.cpp) 从输入形状得到 `M = len(rowptr) - 1` 和 `K = mat.shape[1]`，推导输出形状及类型，选择 FP32 或 FP16 的 Kernel 实例，并设置 AIV 核数。Tiling 数据相当于 CUDA 内核的尺寸参数。
2. [Kernel 的 Process](op_kernel/spmm_sum.cpp#L23) 用 `GetBlockIdx()` 识别当前核，可类比 CUDA 的 `blockIdx.x`。用 `work(r) = r + rowptr[r]` 估算前 `r` 行的工作量，其中 `r` 计入空行的写出成本。每核把工作量区间的两个端点二分映射到行边界，再处理整个行区间。一个超长行会让几个工作量端点落到同一行边界，此时相应的空区间直接结束。
3. [Kernel 的 ComputeTile](op_kernel/spmm_sum.cpp#L64) 每次处理同一行上最多 256 个连续特征。AIV 通过 `DataCopyPad` 把 `mat[col[p], feature:feature+count]` 从 GM 搬进 UB，用 `Muls` 在输入缓冲区保存有权乘积，再用 `Add` 累加到输出缓冲区。每个输出元素都按原 CSR 顺序遍历 `p`，尾块按实际有效元素数搬入和写出。UB 可类比 CUDA shared memory 的片上暂存角色，访存与向量计算通过队列衔接。

## 在 910B 上编译

安装 CANN Toolkit 9.0 或兼容版本及 CMake，然后执行

```bash
source /path/to/cann/set_env.sh
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4
cmake --build build --parallel 4 --target binary package
```

安装包生成在 `build` 目录中。评测精度按题面使用 FP32 的 `atol = rtol = 1e-4` 和 FP16 的 `atol = rtol = 1e-2`。真机复测可以从题面样例、插入空行的版本和 `K = 257` 的尾块用例开始。

## 第一轮优化

先记录同一个 `K` 下度分布均匀与带 hub 两种图的 Kernel 耗时，并对比每核耗时，判断切分后还有多少不均衡。初版以整行为核间切分单位，超长行仍由一个核处理。若 hub 用例拖慢整体，下一版可把同一 hub 的不同特征块分配到多个核。每个特征块依旧从头到尾沿 CSR 顺序累加，仍保持每个输出元素的计算顺序。

如果小 `K` 用例的吞吐偏低，优先检查每条边单独发起一次 `DataCopyPad` 的搬运开销。每轮只改一个因素，保留这版做精度和耗时对照。
