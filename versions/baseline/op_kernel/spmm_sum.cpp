#include "kernel_operator.h"

#include "spmm_sum_tiling.h"
#include "tiling_key_spmm_sum.h"

namespace {
constexpr int32_t kTileFeatures = 256;

template <class DT_VALUE>
class KernelSpmmSum {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat,
                                GM_ADDR out, const SpmmSumTilingData &tiling) {
        rowCount_ = tiling.rowCount;
        featureCount_ = tiling.featureCount;
        rowptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(rowptr), rowCount_ + 1);
        colGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(col));
        valueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_VALUE *>(value));
        matGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_VALUE *>(mat));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_VALUE *>(out), rowCount_ * featureCount_);
    }

    __aicore__ inline void Process() {
        const int64_t block = AscendC::GetBlockIdx();
        const int64_t blockCount = AscendC::GetBlockNum();
        const int64_t totalWork = rowCount_ + rowptrGm_.GetValue(rowCount_);
        const int64_t firstRow = FindRowBoundary(totalWork * block / blockCount);
        const int64_t endRow = FindRowBoundary(totalWork * (block + 1) / blockCount);
        if (firstRow == endRow) {
            return;
        }

        pipe_.InitBuffer(matQueue_, 1, kTileFeatures * sizeof(DT_VALUE));
        pipe_.InitBuffer(outQueue_, 1, kTileFeatures * sizeof(DT_VALUE));

        int64_t begin = rowptrGm_.GetValue(firstRow);
        for (int64_t row = firstRow; row < endRow; ++row) {
            const int64_t end = rowptrGm_.GetValue(row + 1);
            for (int64_t feature = 0; feature < featureCount_; feature += kTileFeatures) {
                const int64_t remaining = featureCount_ - feature;
                const int32_t count = remaining < kTileFeatures ? static_cast<int32_t>(remaining) : kTileFeatures;
                ComputeTile(row, begin, end, feature, count);
            }
            begin = end;
        }
    }

private:
    // Cost prefix = nonzeros traversed + rows written, including empty rows.
    __aicore__ inline int64_t FindRowBoundary(int64_t target) const {
        int64_t low = 0;
        int64_t high = rowCount_;
        while (low < high) {
            const int64_t mid = low + (high - low) / 2;
            if (mid + rowptrGm_.GetValue(mid) < target) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        return low;
    }

    __aicore__ inline void ComputeTile(int64_t row, int64_t begin, int64_t end,
                                       int64_t feature, int32_t count) {
        auto output = outQueue_.AllocTensor<DT_VALUE>();
        AscendC::Duplicate(output, static_cast<DT_VALUE>(0.0f), count);

        const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(DT_VALUE)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<DT_VALUE> pad{false, 0, 0, 0};
        // Each output element visits the nonzeros in the original CSR order.
        for (int64_t p = begin; p < end; ++p) {
            const int64_t matOffset = static_cast<int64_t>(colGm_.GetValue(p)) * featureCount_ + feature;
            const DT_VALUE weight = valueGm_.GetValue(p);
            auto input = matQueue_.AllocTensor<DT_VALUE>();
            AscendC::DataCopyPad(input, matGm_[matOffset], copy, pad);
            matQueue_.EnQue(input);
            input = matQueue_.DeQue<DT_VALUE>();
            // Match the reference's separate multiply and add in the input dtype.
            AscendC::Muls(input, input, weight, count);
            AscendC::Add(output, output, input, count);
            matQueue_.FreeTensor(input);
        }

        outQueue_.EnQue(output);
        output = outQueue_.DeQue<DT_VALUE>();
        AscendC::DataCopyPad(outGm_[row * featureCount_ + feature], output, copy);
        outQueue_.FreeTensor(output);
    }

    int64_t rowCount_;
    int64_t featureCount_;
    AscendC::GlobalTensor<int64_t> rowptrGm_;
    AscendC::GlobalTensor<int32_t> colGm_;
    AscendC::GlobalTensor<DT_VALUE> valueGm_;
    AscendC::GlobalTensor<DT_VALUE> matGm_;
    AscendC::GlobalTensor<DT_VALUE> outGm_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> matQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue_;
};
}  // namespace

template <typename DT_VALUE>
__global__ __aicore__ void spmm_sum(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat,
                                  GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SpmmSumTilingData);
    GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData, tiling_data, tiling);
    KernelSpmmSum<DT_VALUE> op;
    op.Init(rowptr, col, value, mat, out, tiling_data);
    op.Process();
}
