#pragma once
#include "ops.cuh"
#include <atomic>
#include <cuda.h>

// Each session keeps a fixed virtual stride for the 9 K/V and 9 DSA planes.
// The scheduler alone changes mappings, always outside graph capture.
class PagedCache {
    static constexpr int layers = 9, planes = 2 * layers;
    size_t kv = 512 * sizeof(BF), key = 128 * sizeof(BF);
    bool nvfp4_cache = false;
    CUdeviceptr base = 0;
    CUmemAllocationProp prop{};
    CUmemAccessDesc access{};
    int rows = 8192;
    int count = 0;
    size_t live = 0;
    inline static std::atomic<size_t> total{0};
    CUmemGenericAllocationHandle unreleased{};
    bool poisoned = false;

    static const char *why(CUresult rc) {
        const char *msg = nullptr;
        if (cuGetErrorString(rc, &msg) == CUDA_SUCCESS && msg)
            return msg;
        return "CUDA virtual memory operation failed";
    }

    size_t size(int i) const { return rows * (i % planes < layers ? kv : key); }
    CUdeviceptr address(int i) const {
        int plane = i % planes;
        size_t start = plane < layers ? plane * kv : layers * kv + (plane - layers) * key;
        return base + start * CONTEXT + (i / planes) * size(i);
    }

    // Track ownership as soon as the mapping exists. Even a failed access
    // grant must be accounted for if its rollback also fails.
    CUresult map(int i) {
        CUmemGenericAllocationHandle handle;
        auto rc = cuMemCreate(&handle, size(i), &prop, 0);
        if (rc != CUDA_SUCCESS)
            return rc;
        rc = cuMemMap(address(i), size(i), 0, handle, 0);
        if (rc == CUDA_SUCCESS) {
            ++count;
            live += size(i);
            total.fetch_add(size(i), std::memory_order_relaxed);
        }
        auto released = cuMemRelease(handle);
        if (released != CUDA_SUCCESS) {
            unreleased = handle;
            poisoned = true;
            return released;
        }
        if (rc != CUDA_SUCCESS)
            return rc;
#ifdef NANO_PAGE_TEST
        if (fail_access) {
            fail_access = false;
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
#endif
        return cuMemSetAccess(address(i), size(i), &access, 1);
    }

    const char *unmap_to(int target) {
        while (count > target) {
            int i = count - 1;
#ifdef NANO_PAGE_TEST
            i += test_offset;
            bool fail = i == fail_unmap_at;
            if (fail)
                fail_unmap_at = -1;
            auto rc = fail ? CUDA_ERROR_UNKNOWN : cuMemUnmap(address(i), size(i));
#else
            auto rc = cuMemUnmap(address(i), size(i));
#endif
            if (rc != CUDA_SUCCESS) {
                poisoned = true;
                return why(rc);
            }
            --count;
            live -= size(i);
            total.fetch_sub(size(i), std::memory_order_relaxed);
        }
        if (!target && unreleased) {
            auto rc = cuMemRelease(unreleased);
            if (rc != CUDA_SUCCESS)
                return why(rc);
            unreleased = {};
        }
        return nullptr;
    }

  public:
#ifdef NANO_PAGE_TEST
    bool fail_access = false;
    int test_offset = 0, fail_unmap_at = -1, fail_create_at = -1;
#endif
    static constexpr size_t bytes_for(bool use_nvfp4) {
        const size_t kv_bytes = use_nvfp4 ? ::nvfp4::KV_ROW_BYTES : 512 * sizeof(BF);
        const size_t key_bytes = use_nvfp4 ? ::nvfp4::KEY_STRIDE : 128 * sizeof(BF);
        return layers * (kv_bytes + key_bytes) * CONTEXT;
    }
    size_t bytes() const { return layers * (kv + key) * CONTEXT; }
    PagedCache() = default;
    PagedCache(const PagedCache &) = delete;
    PagedCache &operator=(const PagedCache &) = delete;
    ~PagedCache() {
        if (base) {
            // Retry one transient release failure before giving up the range.
            const char *error = unmap_to(0);
            if (error)
                error = unmap_to(0);
            if (!error)
                cuMemAddressFree(base, bytes());
        }
    }

    const char *open(bool use_nvfp4 = false) {
        if (base)
            return "duplicate virtual cache";
        nvfp4_cache = use_nvfp4;
        kv = use_nvfp4 ? ::nvfp4::KV_ROW_BYTES : 512 * sizeof(BF);
        key = use_nvfp4 ? ::nvfp4::KEY_STRIDE : 128 * sizeof(BF);
        rows = 8192;
        CUdevice device;
        auto rc = cuCtxGetDevice(&device);
        if (rc != CUDA_SUCCESS)
            return why(rc);
        int supported = 0;
        rc = cuDeviceGetAttribute(&supported,
                                  CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device);
        if (rc != CUDA_SUCCESS || !supported)
            return "1M profile requires CUDA virtual memory management";
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t page = 0;
        rc = cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (rc != CUDA_SUCCESS)
            return why(rc);
        if (!page || CONTEXT * key % page)
            return "unsupported virtual cache page size";
        while (rows * key % page)
            rows *= 2;
        rc = cuMemAddressReserve(&base, bytes(), 0, 0, 0);
        return rc == CUDA_SUCCESS ? nullptr : why(rc);
    }

    BF *data() const { return reinterpret_cast<BF *>(base); }
    uint8_t *raw() const { return reinterpret_cast<uint8_t *>(base); }
    bool is_nvfp4() const { return nvfp4_cache; }
    size_t kv_stride() const { return kv; }
    size_t key_stride() const { return key; }
    int tile() const { return rows; }
    int mapped() const { return count / planes * rows; }
    bool covers(int end) const { return base && !poisoned && end >= 0 && end <= mapped(); }
    size_t mapped_bytes() const { return live; }
    static size_t total_bytes() { return total.load(std::memory_order_relaxed); }

    const char *grow(int needed) {
        if (poisoned || !base || needed < 0 || needed > CONTEXT)
            return "invalid paged cache growth";
        int saved = count;
        int end = (needed + rows - 1) / rows * planes;
        while (count < end) {
#ifdef NANO_PAGE_TEST
            auto rc = count == fail_create_at ? CUDA_ERROR_OUT_OF_MEMORY : map(count);
            if (rc != CUDA_SUCCESS)
                fail_create_at = -1;
#else
            auto rc = map(count);
#endif
            if (rc != CUDA_SUCCESS) {
                if (auto *error = unmap_to(saved))
                    return error;
                return why(rc);
            }
        }
        return nullptr;
    }

    const char *trim(int keep) {
        if (!base || (poisoned && keep != 0) || keep < 0 || keep > mapped())
            return "invalid paged cache trim";
        int retained = (keep + rows - 1) / rows * planes;
        if (retained == count && !poisoned)
            return nullptr;
        auto rc = cudaStreamSynchronize(cudaStreamPerThread);
        if (rc != cudaSuccess)
            return cudaGetErrorString(rc);
        if (auto *err = unmap_to(retained))
            return err;
        poisoned = false;
        return nullptr;
    }

#ifdef NANO_PAGE_TEST
    const char *test_tail(bool add) {
        if (!add) {
            if (auto *err = trim(0))
                return err;
            test_offset = 0;
            return nullptr;
        }
        if (count)
            return "nonempty test mapping";
        test_offset = (CONTEXT / rows - 1) * planes;
        for (int i = 0; i < planes; ++i) {
            auto rc = map(test_offset + i);
            if (rc != CUDA_SUCCESS)
                return why(rc);
        }
        return nullptr;
    }
#endif
};
