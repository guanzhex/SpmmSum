// Host shape inference and launch configuration.
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/spmm_sum_tiling.h"
#include "../op_kernel/tiling_key_spmm_sum.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto *rowptrShape = context->GetInputShape(0);
    const auto *matShape = context->GetInputShape(3);
    const auto *value = context->GetRequiredInputTensor(2);
    if (rowptrShape == nullptr || matShape == nullptr || value == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &rowptr = rowptrShape->GetStorageShape();
    const auto &mat = matShape->GetStorageShape();
    if (rowptr.GetDimNum() != 1 || mat.GetDimNum() != 2 ||
        rowptr.GetDim(0) <= 1 || mat.GetDim(0) <= 0 || mat.GetDim(1) <= 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t rowCount = rowptr.GetDim(0) - 1;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t aivCores = platform.GetCoreNumAiv();
    if (aivCores <= 0) {
        return ge::GRAPH_FAILED;
    }
    auto *tiling = context->GetTilingData<SpmmSumTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t DT_VALUE = static_cast<uint32_t>(value->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_VALUE);
    tiling->rowCount = rowCount;
    tiling->featureCount = mat.GetDim(1);
    context->SetBlockDim(static_cast<uint32_t>(rowCount < aivCores ? rowCount : aivCores));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *rowptr = context->GetInputShape(0);
    const auto *mat = context->GetInputShape(3);
    auto *out = context->GetOutputShape(0);
    if (rowptr == nullptr || mat == nullptr || out == nullptr ||
        rowptr->GetDimNum() != 1 || mat->GetDimNum() != 2 || rowptr->GetDim(0) == 0) {
        return GRAPH_FAILED;
    }
    const int64_t rowptrLength = rowptr->GetDim(0);
    out->SetDimNum(2);
    out->SetDim(0, rowptrLength < 0 ? -1 : rowptrLength - 1);
    out->SetDim(1, mat->GetDim(1));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    return context->SetOutputDataType(0, context->GetInputDataType(2));
}
}  // namespace ge

namespace ops {
    class SpmmSum : public OpDef {
    public:
        explicit SpmmSum(const char *name) : OpDef(name) {
            this->Input("rowptr")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("col")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("value")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("mat")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("out")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(SpmmSum);
}  // namespace ops
