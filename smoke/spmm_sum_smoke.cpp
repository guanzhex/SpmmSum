#include <acl/acl.h>
#include "aclnn_spmm_sum.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {
void Check(int status, const char *operation) {
    if (status != ACL_SUCCESS) {
        std::cerr << operation << " failed (status " << status << ")\n";
        const char *detail = aclGetRecentErrMsg();
        if (detail != nullptr && detail[0] != '\0') {
            std::cerr << detail << '\n';
        }
        std::exit(EXIT_FAILURE);
    }
}

class DeviceTensor {
public:
    template <typename T>
    DeviceTensor(std::initializer_list<int64_t> shape, aclDataType type,
                 const std::vector<T> &hostData) {
        const size_t bytes = hostData.size() * sizeof(T);
        Check(aclrtMalloc(&data_, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        Check(aclrtMemcpy(data_, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
              "aclrtMemcpy H2D");
        tensor_ = aclCreateTensor(shape.begin(), shape.size(), type, nullptr, 0,
                                  ACL_FORMAT_ND, shape.begin(), shape.size(), data_);
        if (tensor_ == nullptr) {
            Check(1, "aclCreateTensor");
        }
    }

    DeviceTensor(const DeviceTensor &) = delete;
    DeviceTensor &operator=(const DeviceTensor &) = delete;

    ~DeviceTensor() {
        aclDestroyTensor(tensor_);
        aclrtFree(data_);
    }

    aclTensor *Get() const { return tensor_; }

    template <typename T>
    void Read(std::vector<T> &hostData) const {
        const size_t bytes = hostData.size() * sizeof(T);
        Check(aclrtMemcpy(hostData.data(), bytes, data_, bytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "aclrtMemcpy D2H");
    }

private:
    void *data_ = nullptr;
    aclTensor *tensor_ = nullptr;
};


struct Sample {
    int64_t denseRows;
    int64_t features;
    std::vector<int64_t> rowptr;
    std::vector<int32_t> col;
    std::vector<float> value;
    std::vector<float> mat;
};

Sample MakeSample(int64_t rows, int64_t features, bool hub, bool fractional) {
    constexpr int32_t denseRows = 256;
    Sample sample{denseRows, features, {0}, {}, {}, {}};
    std::mt19937 rng(24601);
    auto nextValue = [&]() {
        const int32_t numerator = static_cast<int32_t>(rng() % 101) - 50;
        return numerator / (fractional ? 37.0f : 32.0f);
    };

    for (int64_t row = 0; row < rows; ++row) {
        // Force empty rows at both ends and in the interior. One hub can
        // account for a large fraction of the total work.
        const bool empty = rows > 1 && (row == 0 || row == rows - 1 || row % 11 == 0);
        const int32_t degree = hub && row == rows / 2 ? denseRows :
                               empty ? 0 : 1 + static_cast<int32_t>(rng() % 8);
        const int32_t start = static_cast<int32_t>(rng() % denseRows);
        const auto first = sample.col.size();
        for (int32_t p = 0; p < degree; ++p) {
            sample.col.push_back((start + 37 * p) % denseRows);
            sample.value.push_back(nextValue());
        }
        std::sort(sample.col.begin() + first, sample.col.end());
        sample.rowptr.push_back(static_cast<int64_t>(sample.col.size()));
    }
    sample.mat.resize(sample.denseRows * sample.features);
    std::generate(sample.mat.begin(), sample.mat.end(), nextValue);
    return sample;
}

template <typename T>
T Encode(float value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else {
        return aclFloatToFloat16(value);
    }
}

template <typename T>
float Decode(T value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else {
        return aclFloat16ToFloat(value);
    }
}

template <typename T>
bool RunCase(aclrtStream stream, const std::string &name, const Sample &sample,
             bool replayFirstBadRow = true) {
    constexpr bool fp32 = std::is_same_v<T, float>;
    constexpr aclDataType dtype = fp32 ? ACL_FLOAT : ACL_FLOAT16;
    constexpr float tolerance = fp32 ? 1e-4f : 1e-2f;
    constexpr float unwritten = -999.0f;
    const int64_t rows = static_cast<int64_t>(sample.rowptr.size()) - 1;
    const int64_t features = sample.features;
    std::cout << name << " " << (fp32 ? "FP32" : "FP16") << " M=" << rows
              << " N=" << sample.denseRows << " K=" << features
              << " E=" << sample.col.size() << std::endl;

    std::vector<T> values(sample.value.size());
    std::vector<T> mat(sample.mat.size());
    std::transform(sample.value.begin(), sample.value.end(), values.begin(), Encode<T>);
    std::transform(sample.mat.begin(), sample.mat.end(), mat.begin(), Encode<T>);
    std::vector<T> out(rows * features, Encode<T>(unwritten));

    DeviceTensor rowptrDevice({rows + 1}, ACL_INT64, sample.rowptr);
    DeviceTensor colDevice({static_cast<int64_t>(sample.col.size())}, ACL_INT32, sample.col);
    DeviceTensor valueDevice({static_cast<int64_t>(values.size())}, dtype, values);
    DeviceTensor matDevice({sample.denseRows, features}, dtype, mat);
    DeviceTensor outDevice({rows, features}, dtype, out);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    Check(aclnnSpmmSumGetWorkspaceSize(rowptrDevice.Get(), colDevice.Get(), valueDevice.Get(),
                                       matDevice.Get(), outDevice.Get(), &workspaceSize,
                                       &executor),
          "aclnnSpmmSumGetWorkspaceSize");
    void *workspace = nullptr;
    if (workspaceSize != 0) {
        Check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST),
              "allocate workspace");
    }
    Check(aclnnSpmmSum(workspace, workspaceSize, executor, stream), "aclnnSpmmSum");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    outDevice.Read(out);
    if (workspace != nullptr) {
        Check(aclrtFree(workspace), "free workspace");
    }

    int64_t firstBadRow = -1;
    size_t bad = 0;
    size_t untouched = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t begin = sample.rowptr[row];
        const int64_t end = sample.rowptr[row + 1];
        for (int64_t feature = 0; feature < features; ++feature) {
            T sum = Encode<T>(0.0f);
            for (int64_t p = begin; p < end; ++p) {
                // Materialize the product to prevent contraction into an FP32 FMA.
                const volatile float productValue =
                    Decode(values[p]) * Decode(mat[sample.col[p] * features + feature]);
                const T product = Encode<T>(productValue);
                sum = Encode<T>(Decode(sum) + Decode(product));
            }
            const float expected = Decode(sum);
            const float actual = Decode(out[row * features + feature]);
            // Overflow cases intentionally exercise matching infinities and NaNs.
            if (actual == expected || (std::isnan(actual) && std::isnan(expected)) ||
                (std::isfinite(actual) && std::isfinite(expected) &&
                 std::abs(actual - expected) <= tolerance + tolerance * std::abs(expected))) {
                continue;
            }
            if (bad == 0) {
                firstBadRow = row;
            }
            if (bad < 5) {
                std::cout << "  out[" << row << ", " << feature << "] actual=" << actual
                          << " expected=" << expected << " CSR=[" << begin << ", " << end
                          << ")\n";
            }
            ++bad;
            untouched += actual == unwritten;
        }
    }
    std::cout << (bad == 0 ? "  PASS" : "  FAIL") << " mismatches=" << bad << '/' << out.size()
              << " still_initialized=" << untouched << std::endl;

    if (bad != 0 && replayFirstBadRow && rows > 1) {
        const int64_t begin = sample.rowptr[firstBadRow];
        const int64_t end = sample.rowptr[firstBadRow + 1];
        if (begin < end) {
            Sample singleRow{sample.denseRows, features, {0, end - begin},
                             {sample.col.begin() + begin, sample.col.begin() + end},
                             {sample.value.begin() + begin, sample.value.begin() + end},
                             sample.mat};
            RunCase<T>(stream, "  single-core replay of row " + std::to_string(firstBadRow),
                       singleRow, false);
        }
    }
    return bad == 0;
}
}  // namespace

int main() {
    constexpr int32_t device = 0;  // First runtime-visible device in the container.
    Check(aclInit(nullptr), "aclInit");
    Check(aclrtSetDevice(device), "aclrtSetDevice(0)");
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream), "aclrtCreateStream");

    size_t passed = 0;
    size_t total = 0;
    auto runBothTypes = [&](const std::string &name, const Sample &sample) {
        passed += RunCase<float>(stream, name, sample);
        passed += RunCase<aclFloat16>(stream, name, sample);
        total += 2;
    };

    runBothTypes("sample-with-empty-row",
                 {3, 2, {0, 2, 2, 3}, {0, 1, 2}, {1, 2, 3}, {1, 2, 3, 4, 5, 6}});
    runBothTypes("cancellation", {3, 1, {0, 3}, {0, 1, 2}, {2048, 1, -2048}, {1, 1, 1}});
    runBothTypes("product-rounding", {2, 1, {0, 2}, {0, 1}, {-16640, 129}, {1, 129}});
    passed += RunCase<float>(stream, "fp32-separate-rounding",
                             {2, 1, {0, 2}, {0, 1}, {-16785408, 4097}, {1, 4097}});
    ++total;
    runBothTypes("product-exceeds-half-range", {2, 1, {0, 2}, {0, 1}, {512, -512}, {256, 256}});
    runBothTypes("partial-sum-exceeds-half-range",
                 {3, 1, {0, 3}, {0, 1, 2}, {32768, 32768, -32768}, {1, 1, 1}});
    runBothTypes("output-at-half-limit", {2, 1, {0, 2}, {0, 1}, {32768, 32736}, {1, 1}});
    for (int64_t width : {1, 7, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4096}) {
        runBothTypes("balanced-pattern", MakeSample(97, width, false, false));
    }
    runBothTypes("single-row-hub", MakeSample(1, 257, true, true));
    for (int64_t width : {7, 33, 257}) {
        runBothTypes("multi-row-hub", MakeSample(97, width, true, true));
    }

    Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
    Check(aclrtResetDevice(device), "aclrtResetDevice");
    Check(aclFinalize(), "aclFinalize");
    std::cout << "Passed " << passed << '/' << total << " cases\n";
    return passed == total ? EXIT_SUCCESS : EXIT_FAILURE;
}
