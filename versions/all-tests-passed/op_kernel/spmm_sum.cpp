#include "kernel_operator.h"

#include "spmm_sum_tiling.h"
#include "tiling_key_spmm_sum.h"

namespace {
constexpr int32_t kMaxTileFeatures = 1024;
constexpr int32_t kMatSlotBytes = 32768;  // 32 KB per double-buffer slot
constexpr int32_t kEdgeBatch = 256;
constexpr int32_t kRowBatch = 256;
constexpr int64_t kAlignBytes = 32;

template <class DT_VALUE>
class KernelSpmmSum {
public:
    __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat,
                                GM_ADDR out, const SpmmSumTilingData &tiling) {
        rowCount_ = tiling.rowCount;
        featureCount_ = tiling.featureCount;
        rowptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(rowptr));
        colGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(col));
        valueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_VALUE *>(value));
        matGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_VALUE *>(mat));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_VALUE *>(out));
    }

    __aicore__ inline void Process() {
        const int64_t block = AscendC::GetBlockIdx();
        const int64_t blockCount = AscendC::GetBlockNum();
        const int64_t totalWork = rowCount_ + rowptrGm_.GetValue(rowCount_);
        const int64_t rowAlign = ComputeRowAlign();
        const int64_t firstRow = AlignedRowBoundary(block, blockCount, totalWork, rowAlign);
        const int64_t endRow = AlignedRowBoundary(block + 1, blockCount, totalWork, rowAlign);
        if (firstRow == endRow) {
            return;
        }

        const int32_t alignElem = 32 / static_cast<int32_t>(sizeof(DT_VALUE));
        const int32_t tileFeatures = featureCount_ < kMaxTileFeatures
                                         ? static_cast<int32_t>(featureCount_)
                                         : kMaxTileFeatures;
        alignedTile_ = ((tileFeatures + alignElem - 1) / alignElem) * alignElem;
        const int32_t rowBytes = alignedTile_ * static_cast<int32_t>(sizeof(DT_VALUE));
        edgeGroup_ = kMatSlotBytes / rowBytes;
        if (edgeGroup_ > 64) {
            edgeGroup_ = 64;
        }
        if (edgeGroup_ < 1) {
            edgeGroup_ = 1;
        }

        pipe_.InitBuffer(matQueue_, 2, edgeGroup_ * rowBytes);
        pipe_.InitBuffer(outQueue_, 2, rowBytes);
        pipe_.InitBuffer(rowptrBuf_, ((kRowBatch + 1 + 3) / 4) * 4 * sizeof(int64_t));
        pipe_.InitBuffer(colBuf_, kEdgeBatch * sizeof(int32_t));
        pipe_.InitBuffer(valBuf_, kEdgeBatch * sizeof(DT_VALUE));
        if constexpr (sizeof(DT_VALUE) < sizeof(float)) {
            pipe_.InitBuffer(productBuffer_, alignedTile_ * sizeof(float));
            pipe_.InitBuffer(sumBuffer_, alignedTile_ * sizeof(float));
        }

        auto rowptrLocal = rowptrBuf_.Get<int64_t>();
        const AscendC::DataCopyPadExtParams<int64_t> rowptrPad{false, 0, 0, 0};

        for (int64_t rowBase = firstRow; rowBase < endRow; rowBase += kRowBatch) {
            const int64_t remRows = endRow - rowBase;
            const int32_t chunkRows = remRows < kRowBatch ? static_cast<int32_t>(remRows) : kRowBatch;
            const AscendC::DataCopyExtParams rowptrCopy{
                1, static_cast<uint32_t>((chunkRows + 1) * sizeof(int64_t)), 0, 0, 0};
            AscendC::DataCopyPad(rowptrLocal, rowptrGm_[rowBase], rowptrCopy, rowptrPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int64_t begin = rowptrLocal.GetValue(0);
            for (int32_t r = 0; r < chunkRows; ++r) {
                const int64_t end = rowptrLocal.GetValue(r + 1);
                const int64_t row = rowBase + r;
                for (int64_t feature = 0; feature < featureCount_; feature += kMaxTileFeatures) {
                    const int64_t remaining = featureCount_ - feature;
                    const int32_t count = remaining < kMaxTileFeatures
                                              ? static_cast<int32_t>(remaining)
                                              : kMaxTileFeatures;
                    ComputeTile(row, begin, end, feature, count);
                }
                begin = end;
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }
    }

private:
    __aicore__ inline int64_t ComputeRowAlign() const {
        int64_t a = kAlignBytes;
        int64_t b = (featureCount_ * static_cast<int64_t>(sizeof(DT_VALUE))) % a;
        while (b != 0) {
            const int64_t t = a % b;
            a = b;
            b = t;
        }
        return kAlignBytes / a;
    }

    __aicore__ inline int64_t AlignedRowBoundary(int64_t blockIdx, int64_t blockCount,
                                                 int64_t totalWork, int64_t rowAlign) const {
        if (blockIdx <= 0) {
            return 0;
        }
        if (blockIdx >= blockCount) {
            return rowCount_;
        }
        const int64_t row = FindRowBoundary(totalWork * blockIdx / blockCount);
        return (row / rowAlign) * rowAlign;
    }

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

    __aicore__ inline void PrefetchGroup(const AscendC::LocalTensor<int32_t> &colLocal,
                                         int32_t startIdx, int32_t groupLen,
                                         int64_t feature, int32_t count, bool alignedCopy,
                                         const AscendC::DataCopyExtParams &copy,
                                         const AscendC::DataCopyPadExtParams<DT_VALUE> &pad) {
        auto input = matQueue_.AllocTensor<DT_VALUE>();
        for (int32_t g = 0; g < groupLen; ++g) {
            const int64_t matOffset =
                static_cast<int64_t>(colLocal.GetValue(startIdx + g)) * featureCount_ + feature;
            if (alignedCopy) {
                AscendC::DataCopy(input[g * alignedTile_], matGm_[matOffset], count);
            } else {
                AscendC::DataCopyPad(input[g * alignedTile_], matGm_[matOffset], copy, pad);
            }
        }
        matQueue_.EnQue(input);
    }

    __aicore__ inline void ConsumeGroup(const AscendC::LocalTensor<DT_VALUE> &valLocal,
                                        int32_t startIdx, int32_t groupLen, int32_t count,
                                        AscendC::LocalTensor<float> &sum,
                                        AscendC::LocalTensor<float> &product) {
        auto input = matQueue_.DeQue<DT_VALUE>();
        for (int32_t g = 0; g < groupLen; ++g) {
            const DT_VALUE weight = valLocal.GetValue(startIdx + g);
            if constexpr (sizeof(DT_VALUE) < sizeof(float)) {
                AscendC::Cast(product, input[g * alignedTile_], AscendC::RoundMode::CAST_NONE, count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(sum, product, static_cast<float>(weight), count);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::Axpy(sum, input[g * alignedTile_], weight, count);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        matQueue_.FreeTensor(input);
    }

    __aicore__ inline void ComputeTile(int64_t row, int64_t begin, int64_t end,
                                       int64_t feature, int32_t count) {
        auto output = outQueue_.AllocTensor<DT_VALUE>();
        AscendC::LocalTensor<float> sum;
        AscendC::LocalTensor<float> product;
        if constexpr (sizeof(DT_VALUE) < sizeof(float)) {
            sum = sumBuffer_.Get<float>();
            product = productBuffer_.Get<float>();
        } else {
            sum = output;
        }
        AscendC::Duplicate(sum, 0.0f, count);
        AscendC::PipeBarrier<PIPE_V>();

        const uint32_t copyBytes = static_cast<uint32_t>(count * sizeof(DT_VALUE));
        const bool alignedCopy =
            ((featureCount_ * static_cast<int64_t>(sizeof(DT_VALUE))) % 32 == 0) &&
            ((feature * static_cast<int64_t>(sizeof(DT_VALUE))) % 32 == 0) &&
            (copyBytes % 32 == 0);
        const AscendC::DataCopyExtParams copy{1, copyBytes, 0, 0, 0};
        const AscendC::DataCopyPadExtParams<DT_VALUE> pad{false, 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int32_t> colPad{false, 0, 0, 0};

        auto colLocal = colBuf_.Get<int32_t>();
        auto valLocal = valBuf_.Get<DT_VALUE>();

        for (int64_t pBase = begin; pBase < end; pBase += kEdgeBatch) {
            const int64_t remEdges = end - pBase;
            const int32_t batchEdges = remEdges < kEdgeBatch ? static_cast<int32_t>(remEdges) : kEdgeBatch;

            const AscendC::DataCopyExtParams colCopy{
                1, static_cast<uint32_t>(batchEdges * sizeof(int32_t)), 0, 0, 0};
            const AscendC::DataCopyExtParams valCopy{
                1, static_cast<uint32_t>(batchEdges * sizeof(DT_VALUE)), 0, 0, 0};
            AscendC::DataCopyPad(colLocal, colGm_[pBase], colCopy, colPad);
            AscendC::DataCopyPad(valLocal, valueGm_[pBase], valCopy, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            int32_t prevStart = 0;
            int32_t prevLen = batchEdges < edgeGroup_ ? batchEdges : edgeGroup_;
            PrefetchGroup(colLocal, prevStart, prevLen, feature, count, alignedCopy, copy, pad);

            for (int32_t curStart = prevLen; curStart < batchEdges; curStart += edgeGroup_) {
                const int32_t rem = batchEdges - curStart;
                const int32_t curLen = rem < edgeGroup_ ? rem : edgeGroup_;
                PrefetchGroup(colLocal, curStart, curLen, feature, count, alignedCopy, copy, pad);
                ConsumeGroup(valLocal, prevStart, prevLen, count, sum, product);
                prevStart = curStart;
                prevLen = curLen;
            }
            ConsumeGroup(valLocal, prevStart, prevLen, count, sum, product);

            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }

        if constexpr (sizeof(DT_VALUE) < sizeof(float)) {
            AscendC::Cast(output, sum, AscendC::RoundMode::CAST_RINT, count);
            AscendC::PipeBarrier<PIPE_V>();
        }
        outQueue_.EnQue(output);
        output = outQueue_.DeQue<DT_VALUE>();
        if (alignedCopy) {
            AscendC::DataCopy(outGm_[row * featureCount_ + feature], output, count);
        } else {
            AscendC::DataCopyPad(outGm_[row * featureCount_ + feature], output, copy);
        }
        outQueue_.FreeTensor(output);
    }

    int64_t rowCount_;
    int64_t featureCount_;
    int32_t alignedTile_;
    int32_t edgeGroup_;
    AscendC::GlobalTensor<int64_t> rowptrGm_;
    AscendC::GlobalTensor<int32_t> colGm_;
    AscendC::GlobalTensor<DT_VALUE> valueGm_;
    AscendC::GlobalTensor<DT_VALUE> matGm_;
    AscendC::GlobalTensor<DT_VALUE> outGm_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> matQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowptrBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> colBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> valBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> productBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuffer_;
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