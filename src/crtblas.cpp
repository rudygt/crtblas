#include "crtblas.h"
#include "residues.hpp"
#include "spv_embed.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fenv.h>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kNumModuli = 16;
constexpr uint32_t kNumModuliF128 = 34;
constexpr uint32_t kNumChecked = kNumModuli + 1; // FP64 channels when ACCURATE checks the result

struct SplitPC {
    uint32_t rows;
    uint32_t K;
    uint32_t rows_pad;
    uint32_t K_words;
    uint32_t stride_r;
    uint32_t stride_k;
    int32_t  P;
    uint32_t max_spread;
    uint32_t check;
};

struct GemmDp4aPC {
    uint32_t M;
    uint32_t N;
    uint32_t M_pad;
    uint32_t N_pad;
    uint32_t K_words;
    uint32_t sum_stride;
    uint32_t symmetric;
};

struct ReconstructPC {
    uint32_t M;
    uint32_t N;
    uint32_t stride_r;
    uint32_t stride_c;
    int32_t  P;
    uint32_t sum_stride;
    double   alpha;
    double   beta;
    uint32_t check;
    uint32_t symmetric;
    float    limit; // this and the next one are only used with crtblas_set_verify, like those below
    uint32_t seed;
};

struct VerifyPC {
    uint32_t step;
    uint32_t rows;
    uint32_t rows_pad;
    uint32_t K_words;
    uint32_t channels;
    uint32_t first;
    uint32_t seed;
};

// The part of C that a product writes, seen as `outer` rows of `inner` elements in memory
enum class Triangle { None, InnerUpToOuter, InnerFromOuter };

struct ReconstructF128PC {
    uint32_t M;
    uint32_t N;
    uint32_t stride_r;
    uint32_t stride_c;
    int32_t  P;
    uint32_t negate_out;
    uint32_t sum_stride;
    float    limit;
    uint32_t seed;
};

struct NativeFp64PC {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t _pad;
};

static uint32_t round_up(uint32_t x, uint32_t a) {
    return ((x + a - 1u) / a) * a;
}

// Row stride (in INT32 elements) of the raw channel sums. Cooperative matrix stores need
// 16-byte aligned pointers and strides, so rows are padded to a multiple of 4 elements.
static uint32_t sums_row_stride(uint32_t N) {
    return round_up(N, 4u);
}

static int32_t choose_scale_bits(int64_t K) {
    // M_PROD > 2^125.19; require K * 2^(2P) < M_PROD / 4 => 2P + log2(K) <= 123.0
    if (K <= 1) return 56;
    double max_p = std::floor((123.0 - std::log2(static_cast<double>(K))) * 0.5);
    int32_t p = static_cast<int32_t>(max_p);
    if (p > 56) p = 56;
    if (p < 48) p = 48;
    return p;
}

static int32_t choose_scale_bits_f128(int64_t K) {
    // M34_PROD ~ 2^254.9536; require K * 2^(2P) < M34 / 4 => 2P + log2(K) <= 252.5
    if (K <= 1) return 120;
    double max_p = std::floor((252.5 - std::log2(static_cast<double>(K))) * 0.5);
    int32_t p = static_cast<int32_t>(max_p);
    if (p > 120) p = 120;
    if (p < 114) p = 114;
    return p;
}

static bool f128_is_finite(crtblas_f128_t x) {
    return ((x.hi >> 48) & 0x7FFFu) != 0x7FFFu;
}

static bool f128_is_zero(crtblas_f128_t x) {
    return ((x.hi & 0x7FFFFFFFFFFFFFFFull) | x.lo) == 0ull;
}

static bool f128_is_pos_one(crtblas_f128_t x) {
    return x.lo == 0ull && x.hi == 0x3FFF000000000000ull;
}

static bool f128_is_neg_one(crtblas_f128_t x) {
    return x.lo == 0ull && x.hi == 0xBFFF000000000000ull;
}

static __float128 to_q(crtblas_f128_t x) {
    __float128 q{};
    std::memcpy(&q, &x, sizeof(q));
    return q;
}

static crtblas_f128_t from_q(__float128 q) {
    crtblas_f128_t x{};
    std::memcpy(&x, &q, sizeof(x));
    return x;
}

static std::string to_lower(const std::string &s) {
    std::string r = s;
    for (char &c : r) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return r;
}

struct VkBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void *mapped = nullptr;
};

struct PipelineObj {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule mod = VK_NULL_HANDLE;
};

static VkInstance create_vk_instance() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "crtblas";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName = "crtblas";
    app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return inst;
}

static bool check_nv_coopmat_s8_16x16x32(VkInstance inst, VkPhysicalDevice pd, uint32_t subgroup_size) {
    if (subgroup_size != 32u) return false;
    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, nullptr);
    std::vector<VkExtensionProperties> exts(ext_cnt);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, exts.data());
    bool has_nv_cm = false;
    for (const auto &e : exts) {
        if (std::strcmp(e.extensionName, VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
            has_nv_cm = true;
            break;
        }
    }
    if (!has_nv_cm) return false;

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesNV fcm{};
    fcm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV;
    f2.pNext = &f12;
    f12.pNext = &fcm;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!fcm.cooperativeMatrix || !f12.shaderInt8 || !f12.storageBuffer8BitAccess ||
        !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope) {
        return false;
    }

    auto pfn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesNV>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesNV"));
    if (!pfn) return false;
    uint32_t prop_cnt = 0;
    pfn(pd, &prop_cnt, nullptr);
    std::vector<VkCooperativeMatrixPropertiesNV> cm_props(prop_cnt);
    for (auto &p : cm_props) p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_NV;
    pfn(pd, &prop_cnt, cm_props.data());
    for (const auto &p : cm_props) {
        if (p.MSize == 16 && p.NSize == 16 && p.KSize == 32 &&
            p.AType == VK_COMPONENT_TYPE_SINT8_NV &&
            p.BType == VK_COMPONENT_TYPE_SINT8_NV &&
            p.CType == VK_COMPONENT_TYPE_SINT32_NV &&
            p.DType == VK_COMPONENT_TYPE_SINT32_NV &&
            p.scope == VK_SCOPE_SUBGROUP_NV) {
            return true;
        }
    }
    return false;
}

// Sizes for gemm_coopmat_khr.comp, in the order of its specialization constants.
struct CoopmatKhrConfig {
    uint32_t cm_m = 0, cm_n = 0, cm_k = 0; // size of a cooperative matrix, or 0 if there is none that fits
    uint32_t acc_m = 0, acc_n = 0;         // cooperative matrices per subgroup
};

// Splits the shader's 128x128 tile evenly among the subgroups of its 256 invocations.
static bool coopmat_khr_config(uint32_t m, uint32_t n, uint32_t k, uint32_t subgroup_size, CoopmatKhrConfig *out) {
    if (subgroup_size < 4u || subgroup_size > 256u || 256u % subgroup_size != 0u) return false;
    if ((k != 16u && k != 32u && k != 64u) || (m != 8u && m != 16u && m != 32u) || (n != 8u && n != 16u && n != 32u)) {
        return false;
    }
    const uint32_t subgroups = 256u / subgroup_size;
    if (subgroups * (m * n / 4u) > 128u * 5u) return false; // shared memory for the edges of C
    const uint32_t cells = (128u / m) * (128u / n);
    if (cells % subgroups != 0u) return false;
    const uint32_t per_group = cells / subgroups;
    if (per_group > 16u) return false; // too many for the registers
    for (uint32_t acc_n : {4u, 2u, 1u}) {
        if (per_group % acc_n != 0u) continue;
        const uint32_t acc_m = per_group / acc_n;
        if ((128u / m) % acc_m != 0u || (128u / n) % acc_n != 0u) continue;
        *out = CoopmatKhrConfig{m, n, k, acc_m, acc_n};
        return true;
    }
    return false;
}

static CoopmatKhrConfig find_khr_coopmat(VkInstance inst, VkPhysicalDevice pd, uint32_t subgroup_size) {
    CoopmatKhrConfig best;
    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, nullptr);
    std::vector<VkExtensionProperties> exts(ext_cnt);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, exts.data());
    if (std::none_of(exts.begin(), exts.end(), [](const VkExtensionProperties &e) {
            return std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
        })) {
        return best;
    }

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{};
    fcm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    f2.pNext = &f12;
    f12.pNext = &f13;
    f13.pNext = &fcm;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!fcm.cooperativeMatrix || !f12.shaderInt8 || !f12.storageBuffer8BitAccess || !f12.vulkanMemoryModel ||
        !f12.vulkanMemoryModelDeviceScope || !f13.computeFullSubgroups) {
        return best;
    }

    auto pfn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (!pfn) return best;
    uint32_t cnt = 0;
    pfn(pd, &cnt, nullptr);
    std::vector<VkCooperativeMatrixPropertiesKHR> props(cnt);
    for (auto &p : props) p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    pfn(pd, &cnt, props.data());
    for (const auto &p : props) {
        CoopmatKhrConfig c;
        if (p.AType == VK_COMPONENT_TYPE_SINT8_KHR && p.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
            p.CType == VK_COMPONENT_TYPE_SINT32_KHR && p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
            !p.saturatingAccumulation && p.scope == VK_SCOPE_SUBGROUP_KHR &&
            coopmat_khr_config(p.MSize, p.NSize, p.KSize, subgroup_size, &c) &&
            c.cm_m * c.cm_n * c.cm_k > best.cm_m * best.cm_n * best.cm_k) {
            best = c;
        }
    }
    return best;
}

static void query_device_info(VkInstance inst, VkPhysicalDevice pd, uint32_t idx, crtblas_device_info_t *info) {
    std::memset(info, 0, sizeof(*info));
    info->index = idx;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceSubgroupProperties sub_props{};
    sub_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceShaderIntegerDotProductProperties dp_props{};
    dp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;

    props2.pNext = &sub_props;
    sub_props.pNext = &dp_props;
    vkGetPhysicalDeviceProperties2(pd, &props2);

    std::snprintf(info->name, sizeof(info->name), "%s", props2.properties.deviceName);
    info->vendor_id = props2.properties.vendorID;
    info->device_type = static_cast<uint32_t>(props2.properties.deviceType);
    info->subgroup_size = sub_props.subgroupSize;
    info->max_shared_mem = props2.properties.limits.maxComputeSharedMemorySize;

    bool api_13 = (props2.properties.apiVersion >= VK_API_VERSION_1_3);
    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    if (api_13) {
        feats2.pNext = &f13;
    }
    vkGetPhysicalDeviceFeatures2(pd, &feats2);

    info->has_fp64 = feats2.features.shaderFloat64 ? 1 : 0;
    info->has_int64 = feats2.features.shaderInt64 ? 1 : 0;
    // Testing only: accept devices that support packed 4x8 dot products without hardware
    // acceleration (e.g. Mesa llvmpipe), so the test suite can run without a GPU.
    const char *soft_env = std::getenv("CRTBLAS_ALLOW_SOFT_DP4A");
    bool allow_soft = soft_env && std::strcmp(soft_env, "1") == 0;
    bool has_dp = api_13 && f13.shaderIntegerDotProduct;
    info->has_dp4a_signed =
        (has_dp && (allow_soft || dp_props.integerDotProduct4x8BitPackedSignedAccelerated)) ? 1 : 0;
    info->has_dp4a_unsigned =
        (has_dp && (allow_soft || dp_props.integerDotProduct4x8BitPackedUnsignedAccelerated)) ? 1 : 0;
    info->has_coop_matrix = (api_13 && check_nv_coopmat_s8_16x16x32(inst, pd, info->subgroup_size)) ? 1 : 0;
}

} // namespace

struct crtblas_ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    float timestamp_period_ns = 1.0f;
    uint32_t timestamp_valid_bits = 0;
    uint64_t max_storage_buffer_range = 0;
    uint64_t max_mem_alloc_size = 0;
    uint32_t max_wg_count[3] = {65535u, 65535u, 65535u};
    crtblas_device_info_t info{};
    crtblas_accuracy_t accuracy = CRTBLAS_ACCURACY_FAST;
    bool has_explicit_spread = false;
    uint32_t max_spread = 0;

    uint32_t effective_max_spread(int32_t P, bool is_f128) const {
        if (has_explicit_spread) return max_spread;
        if (accuracy == CRTBLAS_ACCURACY_ACCURATE) {
            int32_t floor_bits = is_f128 ? 88 : 40;
            return (P > floor_bits) ? static_cast<uint32_t>(P - floor_bits) : 0u;
        }
        return 0u;
    }

    bool should_fallback(uint32_t flags, uint32_t eff_spread) const {
        if (flags & CRTBLAS_FLAG_NONFINITE) return true;
        if (eff_spread != 0u && (flags & CRTBLAS_FLAG_SPREAD) && (flags & CRTBLAS_FLAG_INACCURATE)) return true;
        if (accuracy == CRTBLAS_ACCURACY_STRICT && (flags & CRTBLAS_FLAG_TRUNCATED)) return true;
        return false;
    }

    // The status of a product with these flags
    crtblas_status_t verdict(uint32_t flags, uint32_t eff_spread) const {
        if (flags & CRTBLAS_FLAG_CORRUPTED) return CRTBLAS_ERR_CORRUPTED;
        return should_fallback(flags, eff_spread) ? CRTBLAS_ERR_FALLBACK : CRTBLAS_OK;
    }

    // See crtblas_set_verify and shaders/verify.glsl
    crtblas_verify_t verify = CRTBLAS_VERIFY_OFF;
    std::mt19937 verify_random;
    uint32_t verify_seed = 0;    // of the current product
    uint64_t verify_groups = 0;  // of the current product: what the total must be

    // Copy the flags of a product, and evaluate its check
    void read_flags(const void *from, uint32_t flags[4]) const {
        std::memcpy(flags, from, 16);
        if (verify == CRTBLAS_VERIFY_FULL && (flags[2] | uint64_t{flags[3]} << 32) != verify_groups) {
            flags[0] |= CRTBLAS_FLAG_CORRUPTED;
        }
    }

    // The largest possible size of a reconstructed whole number, K 2^(2P), divided by the product of the moduli,
    // which is a little more than 2^log2_moduli. The rounding of both sides needs much less than the extra 1e-5.
    static float size_limit(uint32_t K, int32_t P, double log2_moduli) {
        return static_cast<float>(1.00001 * K * std::exp2(2 * P - log2_moduli));
    }
    std::vector<std::pair<VkDeviceSize, int32_t>> wrong_sums; // see crtblas_debug_corrupt_sum

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;

    bool use_coopmat = false;
    PipelineObj pipe_split;
    PipelineObj pipe_split_f128;
    PipelineObj pipe_gemm;
    PipelineObj pipe_coopmat;
    PipelineObj pipe_recon;
    PipelineObj pipe_recon_f128;
    PipelineObj pipe_native;
    PipelineObj pipe_verify, pipe_recon_checked[2], pipe_recon_f128_checked[2]; // [fast, full], see crtblas_set_verify
    PipelineObj pipe_residues, pipe_residues_solve; // created when they are first used
    uint32_t residues_constants[3] = {};            // of pipe_residues_solve

    VkDescriptorSet ds_split_a = VK_NULL_HANDLE;
    VkDescriptorSet ds_split_b = VK_NULL_HANDLE;
    VkDescriptorSet ds_split_f128_a = VK_NULL_HANDLE;
    VkDescriptorSet ds_split_f128_b = VK_NULL_HANDLE;
    VkDescriptorSet ds_gemm = VK_NULL_HANDLE;
    VkDescriptorSet ds_recon = VK_NULL_HANDLE;
    VkDescriptorSet ds_recon_f128 = VK_NULL_HANDLE;
    VkDescriptorSet ds_native = VK_NULL_HANDLE;
    VkDescriptorSet ds_verify = VK_NULL_HANDLE;
    VkDescriptorSet ds_recon_f128_checked = VK_NULL_HANDLE;
    VkDescriptorSet ds_residues = VK_NULL_HANDLE;
    VkDescriptorSet ds_residues_solve = VK_NULL_HANDLE;

    // Set by split_gemm while it computes one block of a large product
    bool splitting = false;
    uint32_t split_channels = 0;       // FP64 channels of every block, or 0
    bool reuse_a = false, reuse_b = false; // the residues of A or B are still there from the previous block
    bool keep_a = false;               // the blocks are ordered so that A is reused
    uint32_t split_flags = 0;          // flags of the previous blocks
    bool out_of_memory = false;        // the last call failed because it could not allocate its buffers
    uint64_t device_heap_bytes = 0;    // largest device-local memory heap

    Triangle triangle = Triangle::None; // set by crtblas_dsyrk

    // Reusable buffers
    VkBuf d_A, d_B, d_C;
    VkBuf z_Ar, z_Ai, z_Br, z_Bi, z_Pr, z_Pi;
    VkBuf d_expA, d_expB;
    VkBuf d_packA, d_packB;
    VkBuf d_sums;
    VkBuf d_flags;
    VkBuf d_combined; // for the check of the products
    VkBuf h_stage_up;
    VkBuf h_stage_down;

    // Large host matrices are transferred in pieces, so that the CPU copies one while the GPU transfers another.
    static constexpr VkDeviceSize kPieceBytes = VkDeviceSize{4} << 20;
    static constexpr uint32_t kPieceSlots = 16;
    VkCommandBuffer piece_cmd[kPieceSlots] = {};
    VkFence piece_fence[kPieceSlots] = {};
    bool piece_busy[kPieceSlots] = {};
    uint32_t next_slot = 0;
    uint32_t direct_types = 0; // memory types for GPU memory that the CPU can write to, or 0

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref = 0) {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        if (pref) {
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if ((type_bits & (1u << i)) &&
                    (mp.memoryTypes[i].propertyFlags & (req | pref)) == (req | pref)) {
                    return i;
                }
            }
        }
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    void destroy_buf(VkBuf &b) {
        if (b.mapped && b.memory) {
            vkUnmapMemory(device, b.memory);
            b.mapped = nullptr;
        }
        if (b.buffer) {
            vkDestroyBuffer(device, b.buffer, nullptr);
            b.buffer = VK_NULL_HANDLE;
        }
        if (b.memory) {
            vkFreeMemory(device, b.memory, nullptr);
            b.memory = VK_NULL_HANDLE;
        }
        b.size = 0;
    }

    bool ensure_buf(VkBuf &b, VkDeviceSize needed, VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags mem_req, VkMemoryPropertyFlags mem_pref = 0,
                    bool map_it = false) {
        if (needed == 0) needed = 64;
        if (b.buffer && b.size >= needed) return true;
        destroy_buf(b);

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = needed;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &b.buffer) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, b.buffer, &mr);
        uint32_t types = mr.memoryTypeBits;
        if (map_it && (mem_req & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) types &= direct_types;
        uint32_t mt = find_mem_type(types, mem_req, mem_pref);
        if (mt == UINT32_MAX) {
            destroy_buf(b);
            return false;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(device, &mai, nullptr, &b.memory) != VK_SUCCESS) {
            destroy_buf(b);
            return false;
        }
        if (vkBindBufferMemory(device, b.buffer, b.memory, 0) != VK_SUCCESS) {
            destroy_buf(b);
            return false;
        }
        if (map_it) {
            if (vkMapMemory(device, b.memory, 0, needed, 0, &b.mapped) != VK_SUCCESS) {
                destroy_buf(b);
                return false;
            }
        }
        b.size = needed;
        return true;
    }

    // A buffer in GPU memory for a host matrix, mapped if the CPU can write to that memory
    bool ensure_input_buf(VkBuf &b, VkDeviceSize needed, VkBufferUsageFlags usage) {
        return (direct_types != 0 &&
                ensure_buf(b, needed, usage,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true)) ||
               ensure_buf(b, needed, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    bool create_pipeline(PipelineObj &p, const uint32_t *code, size_t code_bytes,
                         uint32_t num_bindings, uint32_t pc_size,
                         const VkSpecializationInfo *constants = nullptr, bool full_subgroups = false,
                         VkPipelineCreateFlags flags = 0) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code_bytes;
        smci.pCode = code;
        if (vkCreateShaderModule(device, &smci, nullptr, &p.mod) != VK_SUCCESS) return false;

        std::vector<VkDescriptorSetLayoutBinding> binds(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = num_bindings;
        dslci.pBindings = binds.data();
        if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &p.dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = pc_size;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = pc_size ? 1 : 0;
        plci.pPushConstantRanges = pc_size ? &pcr : nullptr;
        if (vkCreatePipelineLayout(device, &plci, nullptr, &p.layout) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = flags;
        cpci.layout = p.layout;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = p.mod;
        cpci.stage.pName = "main";
        cpci.stage.pSpecializationInfo = constants;
        if (full_subgroups) cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipeline) != VK_SUCCESS) {
            return false;
        }
        return true;
    }

    void destroy_pipeline(PipelineObj &p) {
        if (p.pipeline) vkDestroyPipeline(device, p.pipeline, nullptr);
        if (p.layout) vkDestroyPipelineLayout(device, p.layout, nullptr);
        if (p.dsl) vkDestroyDescriptorSetLayout(device, p.dsl, nullptr);
        if (p.mod) vkDestroyShaderModule(device, p.mod, nullptr);
        p = {};
    }

    void bind_buffers(VkDescriptorSet ds, const std::vector<VkBuffer> &bufs) {
        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<VkWriteDescriptorSet> writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            infos[i].buffer = bufs[i];
            infos[i].offset = 0;
            infos[i].range = VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    void mem_barrier(VkCommandBuffer cb) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(
            cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    bool submit(VkCommandBuffer cb, VkFence done) {
        vkResetFences(device, 1, &done);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        return vkQueueSubmit(queue, 1, &si, done) == VK_SUCCESS;
    }

    bool wait() { return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS; }

    bool submit_and_wait() { return submit(cmd, fence) && wait(); }

    bool wait_piece(uint32_t slot) {
        if (!piece_busy[slot]) return true;
        piece_busy[slot] = false;
        return vkWaitForFences(device, 1, &piece_fence[slot], VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool wait_all_pieces() {
        bool ok = true;
        for (uint32_t i = 0; i < kPieceSlots; ++i) ok = wait_piece(i) && ok;
        return ok;
    }

    // Copy one piece on its own, before everything that is submitted later.
    bool submit_piece(VkBuffer src, VkBuffer dst, const VkBufferCopy &region) {
        const uint32_t slot = next_slot;
        if (!wait_piece(slot)) return false;
        VkCommandBuffer cb = piece_cmd[slot];
        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
        vkCmdCopyBuffer(cb, src, dst, 1, &region);
        VkMemoryBarrier mb{}; // only downloads need it
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
        if (vkEndCommandBuffer(cb) != VK_SUCCESS || !submit(cb, piece_fence[slot])) return false;
        piece_busy[slot] = true;
        next_slot = (slot + 1) % kPieceSlots;
        return true;
    }

    static bool in_pieces(VkDeviceSize bytes) { return bytes >= 2 * kPieceBytes; }

    static int64_t rows_per_piece(VkDeviceSize row_bytes) {
        return std::max<int64_t>(1, static_cast<int64_t>(kPieceBytes / row_bytes));
    }

    // Bring a host matrix into `dst`, before the commands that are recorded in `cmd` after this call.
    // `pack(first, last, to)` copies rows to `to`. `offset` is the used part of the upload staging buffer.
    template <typename Pack>
    bool upload(const VkBuf &dst, int64_t rows, VkDeviceSize row_bytes, VkDeviceSize &offset, Pack pack) {
        if (dst.mapped) {
            pack(0, rows, static_cast<uint8_t *>(dst.mapped));
            return true;
        }
        auto *stage = static_cast<uint8_t *>(h_stage_up.mapped) + offset;
        const VkDeviceSize start = offset, bytes = static_cast<VkDeviceSize>(rows) * row_bytes;
        offset += bytes;
        if (!in_pieces(bytes)) {
            pack(0, rows, stage);
            const VkBufferCopy region{start, 0, bytes};
            vkCmdCopyBuffer(cmd, h_stage_up.buffer, dst.buffer, 1, &region);
            return true;
        }
        const int64_t step = rows_per_piece(row_bytes);
        for (int64_t first = 0; first < rows; first += step) {
            const int64_t last = std::min(rows, first + step);
            const VkDeviceSize at = static_cast<VkDeviceSize>(first) * row_bytes;
            pack(first, last, stage + at);
            const VkBufferCopy region{start + at, at, static_cast<VkDeviceSize>(last - first) * row_bytes};
            if (!submit_piece(h_stage_up.buffer, dst.buffer, region)) return false;
        }
        return true;
    }

    // Submit `cmd`, which computes d_C and the flags, and the transfer of both. Returns when the flags are there.
    bool run_and_download(int64_t rows, VkDeviceSize row_bytes, uint32_t flags[4]) {
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(rows) * row_bytes;
        const VkBufferCopy result{0, 0, bytes}, flag_words{0, bytes, 16};
        if (!in_pieces(bytes)) vkCmdCopyBuffer(cmd, d_C.buffer, h_stage_down.buffer, 1, &result);
        vkCmdCopyBuffer(cmd, d_flags.buffer, h_stage_down.buffer, 1, &flag_words);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS || !submit(cmd, fence)) return false;
        download_slot = next_slot;
        download_next = 0;
        while (in_pieces(bytes) && download_next < rows && download_next < kPieceSlots * rows_per_piece(row_bytes)) {
            if (!submit_download(rows, row_bytes)) return false;
        }
        if (!wait()) return false;
        read_flags(static_cast<const uint8_t *>(h_stage_down.mapped) + bytes, flags);
        return true;
    }

    // Pass the rows of the result to `unpack(first, last, from)` as they arrive. With `all_first`, that starts
    // when all have arrived: the caller's C is then still intact if a transfer fails.
    template <typename Unpack>
    bool finish_download(int64_t rows, VkDeviceSize row_bytes, bool all_first, Unpack unpack) {
        const auto *stage = static_cast<const uint8_t *>(h_stage_down.mapped);
        if (!in_pieces(static_cast<VkDeviceSize>(rows) * row_bytes)) {
            unpack(0, rows, stage);
            return true;
        }
        if (all_first) {
            while (download_next < rows) {
                if (!submit_download(rows, row_bytes)) return false;
            }
            if (!wait_all_pieces()) return false;
            unpack(0, rows, stage);
            return true;
        }
        const int64_t step = rows_per_piece(row_bytes);
        for (int64_t first = 0; first < rows; first += step) {
            if (!wait_piece(download_slot)) return false;
            download_slot = (download_slot + 1) % kPieceSlots;
            if (download_next < rows && !submit_download(rows, row_bytes)) return false;
            unpack(first, std::min(rows, first + step), stage + static_cast<VkDeviceSize>(first) * row_bytes);
        }
        return true;
    }

    uint32_t download_slot = 0; // of the next piece to unpack
    int64_t download_next = 0;  // first row that is not submitted yet

    bool submit_download(int64_t rows, VkDeviceSize row_bytes) {
        const int64_t last = std::min(rows, download_next + rows_per_piece(row_bytes));
        const VkDeviceSize at = static_cast<VkDeviceSize>(download_next) * row_bytes;
        const VkBufferCopy region{at, at, static_cast<VkDeviceSize>(last - download_next) * row_bytes};
        download_next = last;
        return submit_piece(d_C.buffer, h_stage_down.buffer, region);
    }

    bool check_limits_n(int64_t M, int64_t N, int64_t K, bool need_ozaki,
                        uint32_t num_ch, uint64_t elem_bytes) const {
        if (M <= 0 || N <= 0 || K <= 0) return false;
        if (need_ozaki && K > 131071) return false;
        if (M > UINT32_MAX / 2 || N > UINT32_MAX / 2 || K > UINT32_MAX / 2) return false;

        uint64_t uM = static_cast<uint64_t>(M);
        uint64_t uN = static_cast<uint64_t>(N);
        uint64_t uK = static_cast<uint64_t>(K);
        uint64_t lim = std::min(max_storage_buffer_range, max_mem_alloc_size);

        auto buf_ok = [lim](uint64_t elems, uint64_t elem_sz) -> bool {
            if (elems > UINT32_MAX) return false; // shaders use 32-bit element indexing
            if (elems > lim / elem_sz) return false;
            return true;
        };

        if (!buf_ok(uM * uK, elem_bytes) ||
            !buf_ok(uK * uN, elem_bytes) ||
            !buf_ok(uM * uN, elem_bytes)) {
            return false;
        }
        if (need_ozaki) {
            uint64_t tile_mn = use_coopmat ? 128ull : 64ull;
            uint64_t tile_k  = use_coopmat ? 64ull  : 32ull;
            uint64_t M_pad = ((uM + tile_mn - 1ull) / tile_mn) * tile_mn;
            uint64_t N_pad = ((uN + tile_mn - 1ull) / tile_mn) * tile_mn;
            uint64_t K_pad = ((uK + tile_k  - 1ull) / tile_k)  * tile_k;
            uint64_t K_words = K_pad / 4ull;

            if (M_pad > max_wg_count[0] || N_pad > max_wg_count[0] ||
                (N_pad / tile_mn) > max_wg_count[0] ||
                (M_pad / tile_mn) > max_wg_count[1] ||
                num_ch > max_wg_count[2] ||
                ((uN + 15ull) / 16ull) > max_wg_count[0] ||
                ((uM + 15ull) / 16ull) > max_wg_count[1]) {
                return false;
            }
            if (!buf_ok(static_cast<uint64_t>(num_ch) * M_pad * K_words, sizeof(uint32_t)) ||
                !buf_ok(static_cast<uint64_t>(num_ch) * N_pad * K_words, sizeof(uint32_t)) ||
                !buf_ok(static_cast<uint64_t>(num_ch) * uM * sums_row_stride(static_cast<uint32_t>(uN)), sizeof(int32_t))) {
                return false;
            }
        } else {
            if (((uN + 31ull) / 32ull) > max_wg_count[0] ||
                ((uM + 31ull) / 32ull) > max_wg_count[1]) {
                return false;
            }
        }
        return true;
    }

    bool check_limits(int64_t M, int64_t N, int64_t K, bool need_ozaki) const {
        return check_limits_n(M, N, K, need_ozaki, kNumModuli, sizeof(double));
    }

    // ACCURATE accepts a wide exponent spread if the result is still accurate. That check needs one
    // more channel. Without room for it, or with an explicit limit, only the spread counts.
    uint32_t fp64_channels(int64_t M, int64_t N, int64_t K) const {
        if (split_channels != 0) return split_channels;
        bool check = accuracy == CRTBLAS_ACCURACY_ACCURATE && !has_explicit_spread &&
                     check_limits_n(M, N, K, true, kNumChecked, sizeof(double));
        return check ? kNumChecked : kNumModuli;
    }

    // Whether a host product fits in the GPU's buffer limits and, leaving some room, in its memory.
    // `io_factor` is the size of all input and output buffers relative to one A, B and C of `elem_bytes`.
    // A `symmetric` product needs no buffers for B.
    bool fits(int64_t M, int64_t N, int64_t K, uint32_t num_ch, uint64_t elem_bytes, double io_factor = 1.0,
              bool symmetric = false) const {
        if (!check_limits_n(M, N, K, true, num_ch, elem_bytes)) return false;
        double m = static_cast<double>(M), n = static_cast<double>(N), k = static_cast<double>(K);
        double inputs = symmetric ? m * k : m * k + n * k;
        double bytes = io_factor * static_cast<double>(elem_bytes) * (inputs + m * n) + num_ch * (inputs + 4.0 * m * n);
        return bytes <= 0.85 * static_cast<double>(device_heap_bytes);
    }

    uint64_t ts_delta(uint64_t end_v, uint64_t start_v) const {
        if (timestamp_valid_bits == 0) return 0;
        if (timestamp_valid_bits >= 64) return end_v - start_v;
        uint64_t mask = (1ull << timestamp_valid_bits) - 1ull;
        return (end_v - start_v) & mask;
    }

    void release_host_io_buffers() {
        destroy_buf(d_A);
        destroy_buf(d_B);
        destroy_buf(d_C);
        destroy_buf(z_Ar);
        destroy_buf(z_Ai);
        destroy_buf(z_Br);
        destroy_buf(z_Bi);
        destroy_buf(z_Pr);
        destroy_buf(z_Pi);
    }

    // Free every cached buffer. Each call allocates what it needs and binds it before use, so no
    // descriptor set is used with a destroyed buffer.
    void release_cached_buffers() {
        release_host_io_buffers();
        destroy_buf(d_expA);
        destroy_buf(d_expB);
        destroy_buf(d_packA);
        destroy_buf(d_packB);
        destroy_buf(d_sums);
        destroy_buf(d_combined);
        destroy_buf(h_stage_up);
        destroy_buf(h_stage_down);
    }

    // Run `alloc`, and once more without the buffers cached by earlier calls if it fails: the memory
    // may be held by the planes of another routine, or by buffers sized for another shape.
    template <typename F> bool alloc_or_reclaim(F alloc) {
        out_of_memory = false;
        if (alloc()) return true;
        release_cached_buffers();
        if (alloc()) return true;
        release_cached_buffers();
        out_of_memory = true;
        return false;
    }

    bool ensure_staging(VkDeviceSize up_bytes, VkDeviceSize down_bytes) {
        return ensure_buf(h_stage_up, up_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true) &&
               ensure_buf(h_stage_down, down_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
    }

    bool allocate_ozaki_scratch(uint32_t M, uint32_t N, uint32_t K, uint32_t num_ch,
                                bool can_release_cached = false, bool symmetric = false) {
        VkBufferUsageFlags dev_usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        uint32_t tile_mn = use_coopmat ? 128u : 64u;
        uint32_t tile_k  = use_coopmat ? 64u  : 32u;
        uint32_t M_pad = round_up(M, tile_mn);
        uint32_t N_pad = round_up(N, tile_mn);
        uint32_t K_pad = round_up(K, tile_k);
        uint32_t K_words = K_pad / 4u;

        VkDeviceSize szExpA = 2 * static_cast<VkDeviceSize>(M_pad) * sizeof(int32_t); // exponents and row sums
        VkDeviceSize szExpB = 2 * static_cast<VkDeviceSize>(N_pad) * sizeof(int32_t);
        VkDeviceSize szPackA = static_cast<VkDeviceSize>(num_ch) * M_pad * K_words * sizeof(uint32_t);
        VkDeviceSize szPackB = static_cast<VkDeviceSize>(num_ch) * N_pad * K_words * sizeof(uint32_t);
        VkDeviceSize szSums  = static_cast<VkDeviceSize>(num_ch) * M * sums_row_stride(N) * sizeof(int32_t);

        auto try_alloc = [&]() -> bool {
            return ensure_buf(d_expA, szExpA, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                   (symmetric || ensure_buf(d_expB, szExpB, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) &&
                   ensure_buf(d_packA, szPackA, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                   (symmetric || ensure_buf(d_packB, szPackB, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) &&
                   ensure_buf(d_sums, szSums, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                   ensure_buf(d_flags, 64, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                   (verify != CRTBLAS_VERIFY_FULL ||
                    ensure_buf(d_combined, 2 * static_cast<VkDeviceSize>(num_ch) * K_pad * sizeof(int64_t), dev_usage,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        };
        if (try_alloc()) return true;
        if (can_release_cached) {
            release_cached_buffers();
            return try_alloc();
        }
        return false;
    }

    // In a symmetric product, B is the transpose of A. It has the same residues, so it needs no split.
    void bind_ozaki_buffers(uint32_t num_ch, VkBuffer bufA, VkBuffer bufB, VkBuffer bufC, bool symmetric = false) {
        if (num_ch != kNumModuliF128) {
            bind_buffers(ds_split_a, {bufA, d_expA.buffer, d_packA.buffer, d_flags.buffer});
            if (!symmetric) bind_buffers(ds_split_b, {bufB, d_expB.buffer, d_packB.buffer, d_flags.buffer});
            bind_buffers(ds_recon, {d_sums.buffer, d_expA.buffer, symmetric ? d_expA.buffer : d_expB.buffer, bufC,
                                    d_flags.buffer});
        } else {
            bind_buffers(ds_split_f128_a, {bufA, d_expA.buffer, d_packA.buffer, d_flags.buffer});
            bind_buffers(ds_split_f128_b, {bufB, d_expB.buffer, d_packB.buffer, d_flags.buffer});
            bind_buffers(ds_recon_f128, {d_sums.buffer, d_expA.buffer, d_expB.buffer, bufC});
        }
        const VkBuffer packB = symmetric ? d_packA.buffer : d_packB.buffer;
        bind_buffers(ds_gemm, {d_packA.buffer, packB, d_sums.buffer});
        if (verify == CRTBLAS_VERIFY_FULL) {
            bind_buffers(ds_verify, {d_packA.buffer, packB, d_combined.buffer, d_flags.buffer});
        }
        if (verify != CRTBLAS_VERIFY_OFF && num_ch == kNumModuliF128) {
            bind_buffers(ds_recon_f128_checked, {d_sums.buffer, d_expA.buffer, d_expB.buffer, bufC, d_flags.buffer});
        }
    }

    bool allocate_workspace_n(uint32_t M, uint32_t N, uint32_t K, bool need_ozaki,
                              uint32_t num_ch, uint64_t elem_bytes, bool symmetric = false) {
        // A later block of a large product may need the buffers for B
        const bool no_b = symmetric && !splitting;
        VkDeviceSize szA = static_cast<VkDeviceSize>(M) * K * elem_bytes;
        VkDeviceSize szB = static_cast<VkDeviceSize>(K) * N * elem_bytes;
        VkDeviceSize szC = static_cast<VkDeviceSize>(M) * N * elem_bytes;
        VkBufferUsageFlags dev_usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        if (!ensure_input_buf(d_A, szA, dev_usage)) return false;
        if (!no_b && !ensure_input_buf(d_B, szB, dev_usage)) return false;
        if (!ensure_input_buf(d_C, szC, dev_usage)) return false;

        if (need_ozaki) {
            if (!allocate_ozaki_scratch(M, N, K, num_ch, false, no_b)) return false;
            bind_ozaki_buffers(num_ch, d_A.buffer, d_B.buffer, d_C.buffer, symmetric);
        } else {
            bind_buffers(ds_native, {d_A.buffer, d_B.buffer, d_C.buffer});
        }
        return true;
    }

    bool allocate_workspace(uint32_t M, uint32_t N, uint32_t K, bool need_ozaki, bool symmetric = false) {
        return allocate_workspace_n(M, N, K, need_ozaki, need_ozaki ? fp64_channels(M, N, K) : kNumModuli,
                                    sizeof(double), symmetric);
    }

    // The tiles run row by row, and each row of tiles reads all of B. If its residues do not fit in the cache of the
    // GPU, that takes up to 1.6 times as long, so do it for one strip of B after another. Strips of too few tiles
    // would keep the GPU busy with several channels at once, which is even slower. So a short rest goes into the last
    // strip, but not a longer one: together they would no longer fit in the cache.
    uint64_t strip_bytes = uint64_t{16} << 20; // of one channel
    uint32_t min_strip_tiles = 256;

    void dispatch_gemm(VkCommandBuffer cb, uint32_t M_pad, uint32_t N_pad, uint32_t K_pad, uint32_t num_ch) {
        const uint32_t tile_mn = use_coopmat ? 128u : 64u;
        const uint32_t tiles_m = M_pad / tile_mn, tiles_n = N_pad / tile_mn;
        const uint32_t strip = std::max(static_cast<uint32_t>(strip_bytes / (uint64_t{K_pad} * tile_mn)),
                                        (min_strip_tiles + tiles_m - 1) / tiles_m);
        for (uint32_t first = 0, width; first < tiles_n; first += width) {
            const uint32_t left = tiles_n - first;
            width = left <= strip || uint64_t{left - strip} * tiles_m < min_strip_tiles / 2 ? left : strip;
            vkCmdDispatchBase(cb, first, 0, 0, width, tiles_m, num_ch);
        }
    }

    // After the INT8 products: write wrong sums if a test asked for them, and do the full check
    void record_verify(VkCommandBuffer cb, const GemmDp4aPC &g, uint32_t num_ch) {
        for (const auto &[index, value] : wrong_sums) {
            const VkDeviceSize at = index * sizeof(int32_t);
            if (at < d_sums.size) vkCmdUpdateBuffer(cb, d_sums.buffer, at, sizeof(int32_t), &value);
        }
        if (!wrong_sums.empty()) mem_barrier(cb);
        wrong_sums.clear();
        if (verify != CRTBLAS_VERIFY_FULL) return;
        verify_seed = verify_random();
        const uint32_t recon_groups[2] = {(g.N + 15u) / 16u, (g.M + 15u) / 16u};
        verify_groups = num_ch + uint64_t{recon_groups[0]} * recon_groups[1];
        const VerifyPC steps[3] = {
            {0u, g.M, g.M_pad, g.K_words, num_ch, 64u + g.N, verify_seed},
            {1u, g.N, g.N_pad, g.K_words, num_ch, 64u, verify_seed},
            {2u, 0u, 0u, g.K_words, num_ch, 0u, verify_seed},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_verify.pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_verify.layout, 0, 1, &ds_verify, 0, nullptr);
        for (const VerifyPC &pc : steps) {
            vkCmdPushConstants(cb, pipe_verify.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, pc.step == 2u ? 1u : (g.K_words + 63u) / 64u, num_ch, 1u);
            if (pc.step != 0u) mem_barrier(cb); // the first two steps are independent
        }
    }

    void record_ozaki_f128_compute(VkCommandBuffer cb,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   uint32_t a_sr, uint32_t a_sk,
                                   uint32_t b_sr, uint32_t b_sk,
                                   uint32_t c_sr, uint32_t c_sc,
                                   int32_t P, uint32_t negate_out,
                                   bool with_timestamps) {
        uint32_t tile_mn = use_coopmat ? 128u : 64u;
        uint32_t tile_k  = use_coopmat ? 64u  : 32u;
        uint32_t M_pad = round_up(M, tile_mn);
        uint32_t N_pad = round_up(N, tile_mn);
        uint32_t K_pad = round_up(K, tile_k);
        uint32_t K_words = K_pad / 4u;

        vkCmdFillBuffer(cb, d_flags.buffer, 0, 16, 0u);
        mem_barrier(cb);

        bool do_ts = with_timestamps && (timestamp_valid_bits > 0);
        if (do_ts) {
            vkCmdResetQueryPool(cb, query_pool, 0, 4);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
        }

        // 1. Split A and B into 34 INT8 residue planes
        uint32_t eff_spread = effective_max_spread(P, true);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_split_f128.pipeline);
        SplitPC pca{M, K, M_pad, K_words, a_sr, a_sk, P, eff_spread, 0u};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_split_f128.layout,
                                0, 1, &ds_split_f128_a, 0, nullptr);
        vkCmdPushConstants(cb, pipe_split_f128.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pca), &pca);
        vkCmdDispatch(cb, M_pad, 1, 1);

        SplitPC pcb{N, K, N_pad, K_words, b_sr, b_sk, P, eff_spread, 0u};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_split_f128.layout,
                                0, 1, &ds_split_f128_b, 0, nullptr);
        vkCmdPushConstants(cb, pipe_split_f128.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcb), &pcb);
        vkCmdDispatch(cb, N_pad, 1, 1);

        mem_barrier(cb);
        if (do_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 1);
        }

        // 2. 34-channel INT8 GEMM (reuses exact same CoopMat / DP4A shader!)
        PipelineObj &gemm_pipe = use_coopmat ? pipe_coopmat : pipe_gemm;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemm_pipe.pipeline);
        GemmDp4aPC pcg{M, N, M_pad, N_pad, K_words, sums_row_stride(N), 0u};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemm_pipe.layout, 0, 1, &ds_gemm, 0, nullptr);
        vkCmdPushConstants(cb, gemm_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcg), &pcg);
        dispatch_gemm(cb, M_pad, N_pad, K_pad, kNumModuliF128);

        mem_barrier(cb);
        record_verify(cb, pcg, kNumModuliF128);
        if (do_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 2);
        }

        // 3. Exact 34-channel CRT -> IEEE-754 binary128 reconstruction
        const PipelineObj &recon = verify == CRTBLAS_VERIFY_OFF ? pipe_recon_f128 : pipe_recon_f128_checked[verify - 1];
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, recon.pipeline);
        ReconstructF128PC pcr{M, N, c_sr, c_sc, P, negate_out, sums_row_stride(N), size_limit(K, P, 254.95), verify_seed};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, recon.layout,
                                0, 1, verify == CRTBLAS_VERIFY_OFF ? &ds_recon_f128 : &ds_recon_f128_checked, 0, nullptr);
        vkCmdPushConstants(cb, recon.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcr), &pcr);
        vkCmdDispatch(cb, (N + 15u) / 16u, (M + 15u) / 16u, 1);

        mem_barrier(cb);
        if (do_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 3);
        }
    }

    void record_ozaki_compute(VkCommandBuffer cb,
                              uint32_t M, uint32_t N, uint32_t K,
                              uint32_t a_sr, uint32_t a_sk,
                              uint32_t b_sr, uint32_t b_sk,
                              uint32_t c_sr, uint32_t c_sc,
                              double alpha, double beta,
                              int32_t P, bool with_timestamps, bool symmetric = false) {
        uint32_t tile_mn = use_coopmat ? 128u : 64u;
        uint32_t tile_k  = use_coopmat ? 64u  : 32u;
        uint32_t M_pad = round_up(M, tile_mn);
        uint32_t N_pad = round_up(N, tile_mn);
        uint32_t K_pad = round_up(K, tile_k);
        uint32_t K_words = K_pad / 4u;

        vkCmdFillBuffer(cb, d_flags.buffer, 0, 16, 0u);
        mem_barrier(cb);

        bool do_ts = with_timestamps && (timestamp_valid_bits > 0);
        if (do_ts) {
            vkCmdResetQueryPool(cb, query_pool, 0, 4);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
        }

        // 1. Split A and B
        uint32_t eff_spread = effective_max_spread(P, false);
        uint32_t num_ch = fp64_channels(M, N, K);
        uint32_t check = num_ch == kNumChecked ? 1u : 0u;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_split.pipeline);
        SplitPC pca{M, K, M_pad, K_words, a_sr, a_sk, P, eff_spread, check};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_split.layout, 0, 1, &ds_split_a, 0, nullptr);
        vkCmdPushConstants(cb, pipe_split.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pca), &pca);
        if (!reuse_a) vkCmdDispatch(cb, M_pad, 1, 1);

        SplitPC pcb{N, K, N_pad, K_words, b_sr, b_sk, P, eff_spread, check};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_split.layout, 0, 1, &ds_split_b, 0, nullptr);
        vkCmdPushConstants(cb, pipe_split.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcb), &pcb);
        if (!reuse_b && !symmetric) vkCmdDispatch(cb, N_pad, 1, 1);

        mem_barrier(cb);
        if (do_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 1);
        }

        // 2. 16-channel INT8 GEMM in one single grid (Tensor Core coopmat or DP4A)
        PipelineObj &gemm_pipe = use_coopmat ? pipe_coopmat : pipe_gemm;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemm_pipe.pipeline);
        GemmDp4aPC pcg{M, N, M_pad, N_pad, K_words, sums_row_stride(N), symmetric ? 1u : 0u};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemm_pipe.layout, 0, 1, &ds_gemm, 0, nullptr);
        vkCmdPushConstants(cb, gemm_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcg), &pcg);
        dispatch_gemm(cb, M_pad, N_pad, K_pad, num_ch);

        mem_barrier(cb);
        record_verify(cb, pcg, num_ch);
        if (do_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 2);
        }

        // 3. Exact CRT reconstruction
        // All three take the same descriptor sets
        const PipelineObj &recon = verify == CRTBLAS_VERIFY_OFF ? pipe_recon : pipe_recon_checked[verify - 1];
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, recon.pipeline);
        ReconstructPC pcr{M, N, c_sr, c_sc, P, sums_row_stride(N), alpha, beta, check, symmetric ? 1u : 0u,
                          size_limit(K, P, 125.19), verify_seed};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, recon.layout, 0, 1, &ds_recon, 0, nullptr);
        vkCmdPushConstants(cb, recon.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcr), &pcr);
        vkCmdDispatch(cb, (N + 15u) / 16u, (M + 15u) / 16u, 1);

        mem_barrier(cb);
        if (do_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 3);
        }
    }

    // Fastest of three INT8 GEMMs of size n x n x n with one of the two shaders, in ms, or a negative number.
    double time_gemm(const PipelineObj &pipe, uint32_t tile_mn, uint32_t n) {
        double best = -1.0;
        for (int i = 0; i < 3; ++i) {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1.0;
            vkCmdFillBuffer(cmd, d_packA.buffer, 0, VK_WHOLE_SIZE, 0x01010101u);
            mem_barrier(cmd);
            vkCmdResetQueryPool(cmd, query_pool, 0, 4);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 0);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            GemmDp4aPC pc{n, n, n, n, n / 4u, n, 0u};
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds_gemm, 0, nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, n / tile_mn, n / tile_mn, kNumModuli);
            mem_barrier(cmd);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 1);
            if (vkEndCommandBuffer(cmd) != VK_SUCCESS || !submit_and_wait()) return -1.0;
            uint64_t ts[2] = {0, 0};
            if (vkGetQueryPoolResults(device, query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
                return -1.0;
            }
            const double ms = static_cast<double>(ts_delta(ts[1], ts[0])) * timestamp_period_ns * 1e-6;
            if (best < 0.0 || ms < best) best = ms;
        }
        return best;
    }

    // A driver can offer cooperative matrices on a GPU without matrix units, where they can be much slower
    // than DP4A. Both shaders compute the same integers, so this only affects the speed.
    bool coopmat_is_faster(bool debug) {
        if (timestamp_valid_bits == 0) return false;
        for (uint32_t n : {128u, 512u}) { // the small one first, because emulation takes long
            const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(kNumModuli) * n * n;
            if (!ensure_buf(d_packA, bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
                !ensure_buf(d_sums, bytes * 4u, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                return false;
            }
            bind_buffers(ds_gemm, {d_packA.buffer, d_packA.buffer, d_sums.buffer});
            const double dp4a = time_gemm(pipe_gemm, 64u, n);
            const double coop = time_gemm(pipe_coopmat, 128u, n);
            if (debug) std::fprintf(stderr, "[crtblas] %u: DP4A %.4f ms, cooperative matrices %.4f ms\n", n, dp4a, coop);
            if (dp4a < 0.0 || coop < 0.0) return false;
            if (n == 128u && coop > 4.0 * dp4a) return false;
            if (n == 512u) return coop < dp4a;
        }
        return false;
    }

    void read_timestamps(crtblas_timing_t *t) {
        if (!t || timestamp_valid_bits == 0) return;
        uint64_t ts[4] = {0, 0, 0, 0};
        if (vkGetQueryPoolResults(device, query_pool, 0, 4, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            double to_ms = static_cast<double>(timestamp_period_ns) * 1e-6;
            t->split_ms       = static_cast<double>(ts_delta(ts[1], ts[0])) * to_ms;
            t->gemm_ms        = static_cast<double>(ts_delta(ts[2], ts[1])) * to_ms;
            t->reconstruct_ms = static_cast<double>(ts_delta(ts[3], ts[2])) * to_ms;
            t->total_gpu_ms   = static_cast<double>(ts_delta(ts[3], ts[0])) * to_ms;
        }
    }
};

extern "C" {

int crtblas_list_devices(crtblas_device_info_t *out, int max_count) {
    VkInstance inst = create_vk_instance();
    if (!inst) return 0;
    uint32_t cnt = 0;
    vkEnumeratePhysicalDevices(inst, &cnt, nullptr);
    std::vector<VkPhysicalDevice> pds(cnt);
    vkEnumeratePhysicalDevices(inst, &cnt, pds.data());
    if (out && max_count > 0) {
        int n = std::min(static_cast<int>(cnt), max_count);
        for (int i = 0; i < n; ++i) {
            query_device_info(inst, pds[i], static_cast<uint32_t>(i), &out[i]);
        }
    }
    vkDestroyInstance(inst, nullptr);
    return static_cast<int>(cnt);
}

crtblas_ctx_t *crtblas_create(const char *device_spec) {
    // Vulkan drivers leave floating-point exception flags set while starting up. NumPy checks the
    // flags after each product and would report "invalid value encountered in matmul". They also
    // crash if the caller has enabled traps for these exceptions.
    struct FenvScope {
        fenv_t saved;
        FenvScope() {
            feholdexcept(&saved);
            fesetround(FE_TONEAREST);
        }
        ~FenvScope() { fesetenv(&saved); }
    } fenv_scope;

    if (!device_spec || device_spec[0] == '\0') {
        device_spec = std::getenv("CRTBLAS_DEVICE");
    }

    auto *ctx = new crtblas_ctx();
    ctx->instance = create_vk_instance();
    if (!ctx->instance) {
        delete ctx;
        return nullptr;
    }

    uint32_t cnt = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &cnt, nullptr);
    if (cnt == 0) {
        crtblas_destroy(ctx);
        return nullptr;
    }
    std::vector<VkPhysicalDevice> pds(cnt);
    vkEnumeratePhysicalDevices(ctx->instance, &cnt, pds.data());

    std::vector<crtblas_device_info_t> infos(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        query_device_info(ctx->instance, pds[i], i, &infos[i]);
    }

    auto device_capable = [](const crtblas_device_info_t &d) -> bool {
        return d.has_dp4a_signed && d.has_dp4a_unsigned && d.has_fp64 && d.has_int64;
    };

    int chosen = -1;
    if (device_spec && device_spec[0] != '\0') {
        char *endp = nullptr;
        long idx = std::strtol(device_spec, &endp, 10);
        if (endp && *endp == '\0' && idx >= 0 && idx < static_cast<long>(cnt)) {
            if (device_capable(infos[static_cast<size_t>(idx)])) {
                chosen = static_cast<int>(idx);
            }
        } else {
            std::string needle = to_lower(device_spec);
            for (uint32_t i = 0; i < cnt; ++i) {
                if (to_lower(infos[i].name).find(needle) != std::string::npos && device_capable(infos[i])) {
                    chosen = static_cast<int>(i);
                    break;
                }
            }
        }
    } else {
        // Auto-select: prefer discrete GPU with accelerated DP4A, then integrated GPU with DP4A
        for (uint32_t i = 0; i < cnt; ++i) {
            if (infos[i].device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && device_capable(infos[i])) {
                chosen = static_cast<int>(i);
                break;
            }
        }
        if (chosen < 0) {
            for (uint32_t i = 0; i < cnt; ++i) {
                if (device_capable(infos[i])) {
                    chosen = static_cast<int>(i);
                    break;
                }
            }
        }
    }

    if (chosen < 0) {
        crtblas_destroy(ctx);
        return nullptr;
    }

    ctx->phys = pds[chosen];
    ctx->info = infos[chosen];

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceVulkan11Properties p11{};
    p11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    props2.pNext = &p11;
    vkGetPhysicalDeviceProperties2(ctx->phys, &props2);

    ctx->timestamp_period_ns = props2.properties.limits.timestampPeriod;
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        const VkMemoryHeap &heap = mem_props.memoryHeaps[i];
        if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            ctx->device_heap_bytes = std::max<uint64_t>(ctx->device_heap_bytes, heap.size);
        }
    }
    // Without Resizable BAR, the CPU reaches only a small heap of 256 MiB, which is left to other programs.
    const char *no_direct_env = std::getenv("CRTBLAS_NO_DIRECT_UPLOAD");
    if (!(no_direct_env && std::strcmp(no_direct_env, "1") == 0)) {
        constexpr VkMemoryPropertyFlags kDirect = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            const VkMemoryType &type = mem_props.memoryTypes[i];
            if ((type.propertyFlags & kDirect) == kDirect &&
                mem_props.memoryHeaps[type.heapIndex].size >= ctx->device_heap_bytes / 2) {
                ctx->direct_types |= 1u << i;
            }
        }
    }
    ctx->max_storage_buffer_range = props2.properties.limits.maxStorageBufferRange;
    if (const char *narrow = std::getenv("CRTBLAS_NARROW_STRIPS")) { // to test dispatch_gemm with small products
        const uint32_t tiles = static_cast<uint32_t>(std::strtoul(narrow, nullptr, 10));
        if (tiles != 0) {
            ctx->strip_bytes = 0;
            ctx->min_strip_tiles = tiles;
        }
    }
    if (const char *mb = std::getenv("CRTBLAS_MAX_BUFFER_MB")) { // to test splitting with small products
        const uint64_t bytes = std::strtoull(mb, nullptr, 10) << 20;
        if (bytes != 0) ctx->max_storage_buffer_range = std::min(ctx->max_storage_buffer_range, bytes);
    }
    ctx->max_mem_alloc_size = p11.maxMemoryAllocationSize ? p11.maxMemoryAllocationSize : ctx->max_storage_buffer_range;
    ctx->max_wg_count[0] = props2.properties.limits.maxComputeWorkGroupCount[0];
    ctx->max_wg_count[1] = props2.properties.limits.maxComputeWorkGroupCount[1];
    ctx->max_wg_count[2] = props2.properties.limits.maxComputeWorkGroupCount[2];

    // Pick compute queue family (prefer dedicated compute with timestamps, then any compute with timestamps)
    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_cnt, qfs.data());
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            qfs[i].timestampValidBits > 0) {
            qf = i;
            break;
        }
    }
    if (qf == UINT32_MAX) {
        for (uint32_t i = 0; i < qf_cnt; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
                qf = i;
                break;
            }
        }
    }
    if (qf == UINT32_MAX) {
        for (uint32_t i = 0; i < qf_cnt; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qf = i;
                break;
            }
        }
    }
    if (qf == UINT32_MAX) {
        crtblas_destroy(ctx);
        return nullptr;
    }
    ctx->queue_family = qf;
    ctx->timestamp_valid_bits = qfs[qf].timestampValidBits;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char *no_cm_env = std::getenv("CRTBLAS_NO_COOPMAT");
    bool allow_cm = !(no_cm_env && std::strcmp(no_cm_env, "1") == 0);
    // CRTBLAS_COOPMAT is for testing: "khr" uses the cross-vendor shader even if DP4A is faster, and "nv"
    // uses the shader for VK_NV_cooperative_matrix, which is otherwise only for drivers without the KHR one.
    const char *cm_env = std::getenv("CRTBLAS_COOPMAT");
    const bool force_khr = cm_env && std::strcmp(cm_env, "khr") == 0;
    const bool force_nv = cm_env && std::strcmp(cm_env, "nv") == 0;
    CoopmatKhrConfig khr;
    if (allow_cm && !force_nv && props2.properties.apiVersion >= VK_API_VERSION_1_3) {
        khr = find_khr_coopmat(ctx->instance, ctx->phys, ctx->info.subgroup_size);
    }
    const bool enable_khr = khr.cm_m != 0u;
    const bool enable_nv = allow_cm && !enable_khr && ctx->info.has_coop_matrix != 0;

    VkPhysicalDeviceFeatures feats{};
    feats.shaderFloat64 = VK_TRUE;
    feats.shaderInt64 = VK_TRUE;

    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.shaderIntegerDotProduct = VK_TRUE;

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.shaderInt8 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.vulkanMemoryModel = VK_TRUE;
    f12.vulkanMemoryModelDeviceScope = VK_TRUE;

    VkPhysicalDeviceCooperativeMatrixFeaturesNV fcm{};
    fcm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV;
    fcm.cooperativeMatrix = VK_TRUE;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm_khr{};
    fcm_khr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    fcm_khr.cooperativeMatrix = VK_TRUE;

    std::vector<const char *> dev_exts;
    if (enable_nv) {
        dev_exts.push_back(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME);
        f13.pNext = &f12;
        f12.pNext = &fcm;
    }
    if (enable_khr) {
        dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        f13.computeFullSubgroups = VK_TRUE;
        f13.pNext = &f12;
        f12.pNext = &fcm_khr;
    }

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &feats;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

    if (vkCreateDevice(ctx->phys, &dci, nullptr, &ctx->device) != VK_SUCCESS) {
        crtblas_destroy(ctx);
        return nullptr;
    }
    vkGetDeviceQueue(ctx->device, qf, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qf;
    if (vkCreateCommandPool(ctx->device, &cpci, nullptr, &ctx->cmd_pool) != VK_SUCCESS) {
        crtblas_destroy(ctx);
        return nullptr;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd) != VK_SUCCESS) {
        crtblas_destroy(ctx);
        return nullptr;
    }
    cbai.commandBufferCount = crtblas_ctx::kPieceSlots;
    if (vkAllocateCommandBuffers(ctx->device, &cbai, ctx->piece_cmd) != VK_SUCCESS) {
        crtblas_destroy(ctx);
        return nullptr;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fci, nullptr, &ctx->fence) != VK_SUCCESS) {
        crtblas_destroy(ctx);
        return nullptr;
    }
    for (VkFence &f : ctx->piece_fence) {
        if (vkCreateFence(ctx->device, &fci, nullptr, &f) != VK_SUCCESS) {
            crtblas_destroy(ctx);
            return nullptr;
        }
    }

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 4;
    if (vkCreateQueryPool(ctx->device, &qpci, nullptr, &ctx->query_pool) != VK_SUCCESS) {
        crtblas_destroy(ctx);
        return nullptr;
    }

    if (!ctx->create_pipeline(ctx->pipe_split, crtblas_spv::split_matrix_words,
                              crtblas_spv::split_matrix_size, 4, sizeof(SplitPC)) ||
        !ctx->create_pipeline(ctx->pipe_split_f128, crtblas_spv::split_f128_words,
                              crtblas_spv::split_f128_size, 4, sizeof(SplitPC)) ||
        !ctx->create_pipeline(ctx->pipe_gemm, crtblas_spv::gemm_dp4a_words,
                              crtblas_spv::gemm_dp4a_size, 3, sizeof(GemmDp4aPC), nullptr, false,
                              VK_PIPELINE_CREATE_DISPATCH_BASE_BIT) ||
        !ctx->create_pipeline(ctx->pipe_recon, crtblas_spv::reconstruct_words,
                              crtblas_spv::reconstruct_size, 5, sizeof(ReconstructPC)) ||
        !ctx->create_pipeline(ctx->pipe_recon_f128, crtblas_spv::reconstruct_f128_words,
                              crtblas_spv::reconstruct_f128_size, 4, sizeof(ReconstructF128PC)) ||
        !ctx->create_pipeline(ctx->pipe_native, crtblas_spv::native_fp64_words,
                              crtblas_spv::native_fp64_size, 3, sizeof(NativeFp64PC))) {
        crtblas_destroy(ctx);
        return nullptr;
    }
    bool khr_ready = false;
    if (enable_khr) {
        static_assert(sizeof(khr) == 5 * sizeof(uint32_t), "one specialization constant per field");
        VkSpecializationMapEntry entries[5];
        for (uint32_t i = 0; i < 5; ++i) entries[i] = {i, i * 4u, 4u};
        const VkSpecializationInfo constants{5, entries, sizeof(khr), &khr};
        khr_ready = ctx->create_pipeline(ctx->pipe_coopmat, crtblas_spv::gemm_coopmat_khr_words,
                                         crtblas_spv::gemm_coopmat_khr_size, 3, sizeof(GemmDp4aPC), &constants, true,
                                         VK_PIPELINE_CREATE_DISPATCH_BASE_BIT);
    }
    if (enable_nv) {
        if (ctx->create_pipeline(ctx->pipe_coopmat, crtblas_spv::gemm_coopmat_words,
                                 crtblas_spv::gemm_coopmat_size, 3, sizeof(GemmDp4aPC), nullptr, false,
                                 VK_PIPELINE_CREATE_DISPATCH_BASE_BIT)) {
            ctx->use_coopmat = true;
        }
    }

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 56};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT; // see crtblas_residues::prepare
    dpci.maxSets = 12;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(ctx->device, &dpci, nullptr, &ctx->desc_pool) != VK_SUCCESS) {
        crtblas_destroy(ctx);
        return nullptr;
    }

    VkDescriptorSetLayout dsls[8] = {
        ctx->pipe_split.dsl,
        ctx->pipe_split.dsl,
        ctx->pipe_split_f128.dsl,
        ctx->pipe_split_f128.dsl,
        ctx->pipe_gemm.dsl,
        ctx->pipe_recon.dsl,
        ctx->pipe_recon_f128.dsl,
        ctx->pipe_native.dsl,
    };
    VkDescriptorSet sets[8] = {};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ctx->desc_pool;
    dsai.descriptorSetCount = 8;
    dsai.pSetLayouts = dsls;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, sets) != VK_SUCCESS) {
        crtblas_destroy(ctx);
        return nullptr;
    }
    ctx->ds_split_a      = sets[0];
    ctx->ds_split_b      = sets[1];
    ctx->ds_split_f128_a = sets[2];
    ctx->ds_split_f128_b = sets[3];
    ctx->ds_gemm         = sets[4];
    ctx->ds_recon        = sets[5];
    ctx->ds_recon_f128   = sets[6];
    ctx->ds_native       = sets[7];

    const char *debug_env = std::getenv("CRTBLAS_DEBUG");
    const bool debug = debug_env && std::strcmp(debug_env, "1") == 0;
    if (khr_ready) {
        const bool faster = ctx->coopmat_is_faster(debug);
        ctx->destroy_buf(ctx->d_packA); // leave the memory to the products
        ctx->destroy_buf(ctx->d_sums);
        ctx->use_coopmat = faster || force_khr;
        ctx->info.has_coop_matrix = ctx->use_coopmat ? 1 : 0;
        if (debug) {
            std::fprintf(stderr, "[crtblas] VK_KHR_cooperative_matrix %ux%ux%u, subgroups of %u: %s\n", khr.cm_m,
                         khr.cm_n, khr.cm_k, ctx->info.subgroup_size, ctx->use_coopmat ? "used" : "not used");
        }
    }

    const char *verify_env = std::getenv("CRTBLAS_VERIFY");
    if (verify_env && *verify_env && std::strcmp(verify_env, "off") != 0) {
        const bool fast = std::strcmp(verify_env, "fast") == 0;
        if (!fast && std::strcmp(verify_env, "full") != 0) {
            std::fprintf(stderr, "[crtblas] CRTBLAS_VERIFY must be off, fast or full, not %s\n", verify_env);
            crtblas_destroy(ctx);
            return nullptr;
        }
        if (crtblas_set_verify(ctx, fast ? CRTBLAS_VERIFY_FAST : CRTBLAS_VERIFY_FULL) != CRTBLAS_OK) {
            crtblas_destroy(ctx);
            return nullptr;
        }
    }
    return ctx;
}

void crtblas_destroy(crtblas_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->device) {
        vkDeviceWaitIdle(ctx->device);
        ctx->destroy_buf(ctx->d_A);
        ctx->destroy_buf(ctx->d_B);
        ctx->destroy_buf(ctx->d_C);
        ctx->destroy_buf(ctx->z_Ar);
        ctx->destroy_buf(ctx->z_Ai);
        ctx->destroy_buf(ctx->z_Br);
        ctx->destroy_buf(ctx->z_Bi);
        ctx->destroy_buf(ctx->z_Pr);
        ctx->destroy_buf(ctx->z_Pi);
        ctx->destroy_buf(ctx->d_expA);
        ctx->destroy_buf(ctx->d_expB);
        ctx->destroy_buf(ctx->d_packA);
        ctx->destroy_buf(ctx->d_packB);
        ctx->destroy_buf(ctx->d_sums);
        ctx->destroy_buf(ctx->d_flags);
        ctx->destroy_buf(ctx->d_combined);
        ctx->destroy_buf(ctx->h_stage_up);
        ctx->destroy_buf(ctx->h_stage_down);
        ctx->destroy_pipeline(ctx->pipe_split);
        ctx->destroy_pipeline(ctx->pipe_split_f128);
        ctx->destroy_pipeline(ctx->pipe_gemm);
        ctx->destroy_pipeline(ctx->pipe_coopmat);
        ctx->destroy_pipeline(ctx->pipe_recon);
        ctx->destroy_pipeline(ctx->pipe_recon_f128);
        ctx->destroy_pipeline(ctx->pipe_native);
        ctx->destroy_pipeline(ctx->pipe_verify);
        for (PipelineObj &p : ctx->pipe_recon_checked) ctx->destroy_pipeline(p);
        for (PipelineObj &p : ctx->pipe_recon_f128_checked) ctx->destroy_pipeline(p);
        ctx->destroy_pipeline(ctx->pipe_residues);
        ctx->destroy_pipeline(ctx->pipe_residues_solve);
        if (ctx->desc_pool) vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, nullptr);
        if (ctx->query_pool) vkDestroyQueryPool(ctx->device, ctx->query_pool, nullptr);
        if (ctx->fence) vkDestroyFence(ctx->device, ctx->fence, nullptr);
        for (VkFence f : ctx->piece_fence) {
            if (f) vkDestroyFence(ctx->device, f, nullptr);
        }
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, nullptr);
        vkDestroyDevice(ctx->device, nullptr);
    }
    if (ctx->instance) {
        vkDestroyInstance(ctx->instance, nullptr);
    }
    delete ctx;
}

const crtblas_device_info_t *crtblas_device_info(const crtblas_ctx_t *ctx) {
    return ctx ? &ctx->info : nullptr;
}

void crtblas_set_accuracy(crtblas_ctx_t *ctx, crtblas_accuracy_t mode) {
    if (!ctx) return;
    ctx->accuracy = mode;
    ctx->has_explicit_spread = false;
    ctx->max_spread = 0;
}

void crtblas_set_max_spread(crtblas_ctx_t *ctx, uint32_t max_spread) {
    if (!ctx) return;
    ctx->has_explicit_spread = true;
    ctx->max_spread = max_spread;
}

crtblas_status_t crtblas_set_verify(crtblas_ctx_t *ctx, crtblas_verify_t mode) {
    if (!ctx || mode < CRTBLAS_VERIFY_OFF || mode > CRTBLAS_VERIFY_FULL) return CRTBLAS_ERR_INVALID_ARG;
    if (mode != CRTBLAS_VERIFY_OFF && !ctx->ds_verify) {
        struct Shader { PipelineObj *pipe; const uint32_t *code; size_t size; uint32_t bindings, constants; };
        const Shader shaders[] = {
            {&ctx->pipe_verify, crtblas_spv::verify_words, crtblas_spv::verify_size, 4, sizeof(VerifyPC)},
            {&ctx->pipe_recon_checked[0], crtblas_spv::reconstruct_fast_words, crtblas_spv::reconstruct_fast_size, 5,
             sizeof(ReconstructPC)},
            {&ctx->pipe_recon_checked[1], crtblas_spv::reconstruct_full_words, crtblas_spv::reconstruct_full_size, 5,
             sizeof(ReconstructPC)},
            {&ctx->pipe_recon_f128_checked[0], crtblas_spv::reconstruct_f128_fast_words,
             crtblas_spv::reconstruct_f128_fast_size, 5, sizeof(ReconstructF128PC)},
            {&ctx->pipe_recon_f128_checked[1], crtblas_spv::reconstruct_f128_full_words,
             crtblas_spv::reconstruct_f128_full_size, 5, sizeof(ReconstructF128PC)},
        };
        for (const Shader &x : shaders) {
            ctx->destroy_pipeline(*x.pipe); // left by an earlier call that failed
            if (!ctx->create_pipeline(*x.pipe, x.code, x.size, x.bindings, x.constants)) return CRTBLAS_ERR_VULKAN;
        }
        const VkDescriptorSetLayout layouts[2] = {ctx->pipe_verify.dsl, ctx->pipe_recon_f128_checked[0].dsl};
        VkDescriptorSet sets[2] = {};
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = ctx->desc_pool;
        ai.descriptorSetCount = 2;
        ai.pSetLayouts = layouts;
        if (vkAllocateDescriptorSets(ctx->device, &ai, sets) != VK_SUCCESS) return CRTBLAS_ERR_VULKAN;
        ctx->ds_verify = sets[0];
        ctx->ds_recon_f128_checked = sets[1];
        ctx->verify_random.seed(std::random_device{}());
    }
    ctx->verify = mode;
    return CRTBLAS_OK;
}

void crtblas_debug_corrupt_sum(crtblas_ctx_t *ctx, int64_t index, int32_t value) {
    if (ctx && index >= 0) ctx->wrong_sums.emplace_back(static_cast<VkDeviceSize>(index), value);
}

// Copy padded [channels, M, sums_row_stride(N)] sums into the caller's compact [channels, M, N] array.
static void unpack_sums(const int32_t *src, uint32_t channels, int64_t M, int64_t N, int32_t *dst) {
    int64_t stride = sums_row_stride(static_cast<uint32_t>(N));
    for (int64_t row = 0; row < static_cast<int64_t>(channels) * M; ++row) {
        std::memcpy(dst + row * N, src + row * stride, static_cast<size_t>(N) * sizeof(int32_t));
    }
}

static void pack_2d_to_contig(const double *src, int64_t outer, int64_t inner, int64_t ld, double *dst) {
    if (ld == inner) {
        std::memcpy(dst, src, static_cast<size_t>(outer * inner) * sizeof(double));
    } else {
        for (int64_t i = 0; i < outer; ++i) {
            std::memcpy(dst + i * inner, src + i * ld, static_cast<size_t>(inner) * sizeof(double));
        }
    }
}

// The elements [first, last) of row `outer` that belong to a triangle
static std::pair<int64_t, int64_t> triangle_row(Triangle t, int64_t outer, int64_t inner_size) {
    return {t == Triangle::InnerFromOuter ? outer : 0, t == Triangle::InnerUpToOuter ? outer + 1 : inner_size};
}

static void unpack_contig_to_2d(const double *src, int64_t outer, int64_t inner, int64_t ld, double *dst) {
    if (ld == inner) {
        std::memcpy(dst, src, static_cast<size_t>(outer * inner) * sizeof(double));
    } else {
        for (int64_t i = 0; i < outer; ++i) {
            std::memcpy(dst + i * ld, src + i * inner, static_cast<size_t>(inner) * sizeof(double));
        }
    }
}

} // extern "C"

// A host product as its caller passed it.
template <typename T> struct HostGemm {
    crtblas_layout_t layout;
    bool ta, tb;
    int64_t M, N, K;
    const T *A;
    int64_t lda;
    const T *B;
    int64_t ldb;
    T *C;
    int64_t ldc;
    bool beta_zero;
    crtblas_timing_t *timing;
};

// Whether the memory spans of two matrices, stored as `outer` rows of `inner` elements, overlap.
template <typename T>
static bool overlap(const T *x, int64_t x_outer, int64_t x_inner, int64_t ldx,
                    const T *y, int64_t y_outer, int64_t y_inner, int64_t ldy) {
    auto x0 = reinterpret_cast<uintptr_t>(x), y0 = reinterpret_cast<uintptr_t>(y);
    auto x1 = reinterpret_cast<uintptr_t>(x + (x_outer - 1) * ldx + x_inner);
    auto y1 = reinterpret_cast<uintptr_t>(y + (y_outer - 1) * ldy + y_inner);
    return x0 < y1 && y0 < x1;
}

// Compute a product that does not fit on the GPU in blocks of its rows and columns. An element depends
// only on its own row of op(A) and column of op(B), so it has the same bits as without splitting.
// Splitting K would add rounding errors, so a product with too large K still falls back.
//   fits(m, n)                    whether a block of this size can run
//   block(A, B, C, ldc, m, n, t)  computes one block
//   can_reuse                     the block function keeps the residues of A and B in between
template <typename T, typename Fits, typename Block>
static crtblas_status_t split_gemm(crtblas_ctx_t *ctx, const HostGemm<T> &g, bool can_reuse, Fits fits, Block block) {
    constexpr int64_t kTile = 128; // the larger one of the two tile sizes, to not waste work on padding
    const auto t_start = std::chrono::steady_clock::now();
    const bool out_of_memory = ctx->out_of_memory; // the whole product did not
    ctx->out_of_memory = false;
    if (!fits(std::min(g.M, kTile), std::min(g.N, kTile))) return CRTBLAS_ERR_FALLBACK;

    const bool row_major = g.layout == CRTBLAS_ROW_MAJOR;
    // For a triangle, blocks are square, and only those that contain a part of it are computed
    const Triangle triangle = ctx->triangle;
    const bool upper = (triangle == Triangle::InnerFromOuter) == row_major;
    const int64_t c_outer = row_major ? g.M : g.N, c_inner = row_major ? g.N : g.M;
    // Blocks are written to C right away, unless a later block still needs the old values: as an input,
    // or to leave C as it was if that block is refused. With beta = 0 there is nothing to preserve.
    std::unique_ptr<T[]> result;
    if (!g.beta_zero ||
        overlap(g.C, c_outer, c_inner, g.ldc, g.A, row_major != g.ta ? g.M : g.K, row_major != g.ta ? g.K : g.M, g.lda) ||
        overlap(g.C, c_outer, c_inner, g.ldc, g.B, row_major != g.tb ? g.K : g.N, row_major != g.tb ? g.N : g.K, g.ldb)) {
        result.reset(new (std::nothrow) T[static_cast<size_t>(g.M) * static_cast<size_t>(g.N)]);
        if (!result) return CRTBLAS_ERR_FALLBACK;
    }
    T *out = result ? result.get() : g.C;
    const int64_t ldo = result ? c_inner : g.ldc;

    int64_t rows = 1, cols = 1, m = g.M, n = g.N; // number of blocks, and size of the largest one
    auto part = [](int64_t total, int64_t parts) {
        return std::min(total, ((total + parts - 1) / parts + kTile - 1) / kTile * kTile);
    };
    auto shrink = [&]() -> bool {
        if (m <= kTile && n <= kTile) return false;
        if (triangle != Triangle::None) {
            for (const int64_t old_m = m; m == old_m;) m = n = part(g.M, ++rows);
            cols = rows;
            return true;
        }
        const bool only_rows = n <= kTile || !fits(m, std::min(n, kTile));
        const bool only_cols = m <= kTile || !fits(std::min(m, kTile), n);
        int64_t &parts = (only_rows && m > kTile) || (!only_cols && m >= n) ? rows : cols;
        const int64_t old_m = m, old_n = n;
        while (m == old_m && n == old_n) {
            ++parts;
            m = part(g.M, rows);
            n = part(g.N, cols);
        }
        return true;
    };
    auto halve = [&]() -> bool {
        const int64_t old_size = m * n;
        bool ok = shrink();
        while (ok && 2 * m * n > old_size) ok = shrink();
        return ok;
    };
    auto run_blocks = [&](crtblas_timing_t &sum) -> crtblas_status_t {
        sum = {};
        ctx->split_flags = 0;
        rows = (g.M + m - 1) / m;
        cols = (g.N + n - 1) / n;
        // Keep the operand in GPU memory for which that saves more
        const bool keep_a =
            triangle != Triangle::None || g.M * g.K + rows * g.N * g.K <= cols * g.M * g.K + g.N * g.K;
        ctx->keep_a = can_reuse && keep_a;
        for (int64_t i = 0; i < rows * cols; ++i) {
            const int64_t row = keep_a ? i / cols : i % rows, col = keep_a ? i % cols : i / rows;
            if (triangle != Triangle::None && (upper ? col < row : col > row)) continue;
            const int64_t first_col = triangle != Triangle::None && upper ? row : 0;
            ctx->triangle = row == col ? triangle : Triangle::None;
            const int64_t m0 = row * m, n0 = col * n;
            const int64_t bm = std::min(m, g.M - m0), bn = std::min(n, g.N - n0);
            const T *a = g.A + (row_major != g.ta ? m0 * g.lda : m0);
            const T *b = g.B + (row_major != g.tb ? n0 : n0 * g.ldb);
            const int64_t offset_outer = row_major ? m0 : n0, offset_inner = row_major ? n0 : m0;
            T *c = out + offset_outer * ldo + offset_inner;
            if (result && !g.beta_zero) {
                for (int64_t o = 0; o < (row_major ? bm : bn); ++o) {
                    std::memcpy(c + o * ldo, g.C + (offset_outer + o) * g.ldc + offset_inner,
                                static_cast<size_t>(row_major ? bn : bm) * sizeof(T));
                }
            }
            ctx->reuse_a = can_reuse && keep_a && col > first_col;
            ctx->reuse_b = can_reuse && !keep_a && row > 0;
            crtblas_timing_t t{};
            const crtblas_status_t rc = block(a, b, c, ldo, bm, bn, &t);
            sum.split_ms += t.split_ms;
            sum.gemm_ms += t.gemm_ms;
            sum.reconstruct_ms += t.reconstruct_ms;
            sum.total_gpu_ms += t.total_gpu_ms;
            sum.flags |= t.flags;
            sum.max_spread = std::max(sum.max_spread, t.max_spread);
            ctx->split_flags = sum.flags;
            if (rc != CRTBLAS_OK) return rc;
        }
        return CRTBLAS_OK;
    };

    crtblas_timing_t sum{};
    crtblas_status_t rc = CRTBLAS_ERR_VULKAN;
    ctx->splitting = true;
    bool can_run = !out_of_memory || halve();
    while (can_run && !fits(m, n)) can_run = shrink();
    while (can_run) {
        rc = run_blocks(sum);
        // Other programs and GPU buffers also use memory, so a block may still be too large
        if (rc != CRTBLAS_ERR_VULKAN || !ctx->out_of_memory) break;
        can_run = halve();
    }
    ctx->splitting = ctx->reuse_a = ctx->reuse_b = ctx->keep_a = false;
    ctx->triangle = triangle;
    ctx->split_channels = ctx->split_flags = 0;

    if (rc == CRTBLAS_OK && result) {
        for (int64_t o = 0; o < c_outer; ++o) {
            const auto [first, last] = triangle_row(triangle, o, c_inner);
            std::memcpy(g.C + o * g.ldc + first, out + o * ldo + first, static_cast<size_t>(last - first) * sizeof(T));
        }
    }
    if (g.timing) {
        *g.timing = sum;
        g.timing->total_wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    }
    return rc;
}

extern "C" {

crtblas_status_t crtblas_dgemm(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    double alpha,
    const double *A, int64_t lda,
    const double *B, int64_t ldb,
    double beta,
    double *C, int64_t ldc,
    crtblas_timing_t *timing_out)
{
    if (!ctx || !A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if ((layout != CRTBLAS_ROW_MAJOR && layout != CRTBLAS_COL_MAJOR) ||
        (transa != CRTBLAS_NO_TRANS && transa != CRTBLAS_TRANS && transa != CRTBLAS_CONJ_TRANS) ||
        (transb != CRTBLAS_NO_TRANS && transb != CRTBLAS_TRANS && transb != CRTBLAS_CONJ_TRANS)) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return CRTBLAS_ERR_FALLBACK;
    }

    auto t_start = std::chrono::steady_clock::now();
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));

    // Determine contiguous packed dimensions of A, B, C in host layout
    bool row_major = (layout == CRTBLAS_ROW_MAJOR);
    bool ta = (transa != CRTBLAS_NO_TRANS);
    bool tb = (transb != CRTBLAS_NO_TRANS);

    // Physical matrix shapes in memory (outer x inner):
    // Row-major: C is M x N. A is (ta ? K x M : M x K). B is (tb ? N x K : K x N).
    // Col-major: C is N x M. A is (ta ? M x K : K x M). B is (tb ? K x N : N x K).
    int64_t a_outer = row_major ? (ta ? K : M) : (ta ? M : K);
    int64_t a_inner = row_major ? (ta ? M : K) : (ta ? K : M);
    int64_t b_outer = row_major ? (tb ? N : K) : (tb ? K : N);
    int64_t b_inner = row_major ? (tb ? K : N) : (tb ? N : K);
    int64_t c_outer = row_major ? M : N;
    int64_t c_inner = row_major ? N : M;

    if (lda < a_inner || ldb < b_inner || ldc < c_inner) {
        return CRTBLAS_ERR_INVALID_ARG;
    }

    // BLAS spec: alpha == 0.0 must not multiply A*B (avoids 0.0 * Inf = NaN)
    if (alpha == 0.0) {
        for (int64_t i = 0; i < c_outer; ++i) {
            double *row = C + i * ldc;
            const auto [first, last] = triangle_row(ctx->triangle, i, c_inner);
            if (beta == 0.0) {
                for (int64_t j = first; j < last; ++j) row[j] = 0.0;
            } else if (beta != 1.0) {
                for (int64_t j = first; j < last; ++j) row[j] *= beta;
            }
        }
        if (timing_out) {
            auto t_end = std::chrono::steady_clock::now();
            timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
        return CRTBLAS_OK;
    }

    // A matrix times its own transpose: B needs no upload and no split, and the GPU computes only one
    // triangle. While a large product is split, that needs the residues of A, not those of B.
    const bool symmetric = A == B && lda == ldb && ta != tb && M == N && (!ctx->splitting || ctx->keep_a);

    auto split = [&]() -> crtblas_status_t {
        // Prefer blocks with room for the check of the ACCURATE mode
        const bool check = ctx->accuracy == CRTBLAS_ACCURACY_ACCURATE && !ctx->has_explicit_spread &&
                           ctx->fits(std::min<int64_t>(M, 128), std::min<int64_t>(N, 128), K, kNumChecked, sizeof(double));
        const uint32_t channels = check ? kNumChecked : kNumModuli;
        ctx->split_channels = channels;
        const HostGemm<double> g{layout, ta, tb, M, N, K, A, lda, B, ldb, C, ldc, beta == 0.0, timing_out};
        const crtblas_status_t rc = split_gemm(
            ctx, g, true, [&](int64_t m, int64_t n) { return ctx->fits(m, n, K, channels, sizeof(double)); },
            [&](const double *a, const double *b, double *c, int64_t c_ld, int64_t m, int64_t n, crtblas_timing_t *t) {
                return crtblas_dgemm(ctx, layout, transa, transb, m, n, K, alpha, a, lda, b, ldb, beta, c, c_ld, t);
            });
        ctx->split_channels = 0;
        return rc;
    };
    if (ctx->splitting) {
        if (!ctx->check_limits(M, N, K, true)) return CRTBLAS_ERR_FALLBACK;
    } else {
        ctx->out_of_memory = false;
        const bool want_check = ctx->accuracy == CRTBLAS_ACCURACY_ACCURATE && !ctx->has_explicit_spread;
        if (!ctx->fits(M, N, K, want_check ? kNumChecked : kNumModuli, sizeof(double), 1.0, symmetric)) return split();
    }

    // Strides inside packed contiguous buffers for op(A)[m, k], op(B)[k, n], C[m, n]:
    uint32_t a_sr = (row_major != ta) ? static_cast<uint32_t>(K) : 1u;
    uint32_t a_sk = (row_major != ta) ? 1u : static_cast<uint32_t>(M);
    // split_matrix for B runs over N rows of op(B)^T, i.e. row = n, k = k:
    uint32_t b_sr = (row_major != tb) ? 1u : static_cast<uint32_t>(K);
    uint32_t b_sk = (row_major != tb) ? static_cast<uint32_t>(N) : 1u;
    uint32_t c_sr = row_major ? static_cast<uint32_t>(N) : 1u;
    uint32_t c_sc = row_major ? 1u : static_cast<uint32_t>(M);

    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uN = static_cast<uint32_t>(N);
    uint32_t uK = static_cast<uint32_t>(K);
    int32_t P = choose_scale_bits(K);

    VkDeviceSize szA = static_cast<VkDeviceSize>(M) * K * sizeof(double);
    VkDeviceSize szB = symmetric && !ctx->splitting ? 0 : static_cast<VkDeviceSize>(K) * N * sizeof(double);
    VkDeviceSize szC = static_cast<VkDeviceSize>(M) * N * sizeof(double);

    auto alloc = [&] {
        if (!ctx->allocate_workspace(uM, uN, uK, true, symmetric)) return false;
        const VkDeviceSize staged = (ctx->d_A.mapped ? 0 : szA) + (ctx->d_B.mapped ? 0 : szB) +
                                    (beta == 0.0 || ctx->d_C.mapped ? 0 : szC);
        return ctx->ensure_staging(staged, szC + 16);
    };
    bool allocated;
    if (ctx->reuse_a || ctx->reuse_b) { // reclaiming memory would also free the residues to reuse
        allocated = alloc();
        ctx->out_of_memory = !allocated;
    } else {
        allocated = ctx->alloc_or_reclaim(alloc);
    }
    if (!allocated) {
        return ctx->splitting ? CRTBLAS_ERR_VULKAN : split();
    }

    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);

    // Bring A, B (and C if beta != 0) into GPU memory
    auto upload = [&, offset = VkDeviceSize{0}](const VkBuf &dst, const double *src, int64_t outer, int64_t inner,
                                                int64_t ld) mutable {
        return ctx->upload(dst, outer, inner * sizeof(double), offset, [&](int64_t first, int64_t last, uint8_t *to) {
            pack_2d_to_contig(src + first * ld, last - first, inner, ld, reinterpret_cast<double *>(to));
        });
    };
    if ((!ctx->reuse_a && !upload(ctx->d_A, A, a_outer, a_inner, lda)) ||
        (!ctx->reuse_b && !symmetric && !upload(ctx->d_B, B, b_outer, b_inner, ldb)) ||
        (beta != 0.0 && !upload(ctx->d_C, C, c_outer, c_inner, ldc))) {
        ctx->wait_all_pieces();
        return CRTBLAS_ERR_VULKAN;
    }
    ctx->mem_barrier(ctx->cmd);

    ctx->record_ozaki_compute(ctx->cmd, uM, uN, uK, a_sr, a_sk, b_sr, b_sk, c_sr, c_sc,
                              alpha, beta, P, true, symmetric);

    const VkDeviceSize c_row_bytes = static_cast<VkDeviceSize>(c_inner) * sizeof(double);
    uint32_t flags[4] = {};
    if (!ctx->run_and_download(c_outer, c_row_bytes, flags)) {
        ctx->wait_all_pieces();
        return CRTBLAS_ERR_VULKAN;
    }
    flags[0] |= ctx->split_flags; // A or B may have been split with an earlier block

    if (timing_out) {
        ctx->read_timestamps(timing_out);
        timing_out->flags = flags[0];
        timing_out->max_spread = flags[1];
    }

    uint32_t eff_spread = ctx->effective_max_spread(P, false);
    if (const crtblas_status_t rc = ctx->verdict(flags[0], eff_spread); rc != CRTBLAS_OK) {
        // Safety guard triggered (NaN/Inf, spread, or STRICT truncation) — host C untouched!
        ctx->wait_all_pieces();
        if (timing_out) {
            auto t_end = std::chrono::steady_clock::now();
            timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
        return rc;
    }

    const bool received = ctx->finish_download(
        c_outer, c_row_bytes, beta != 0.0, [&](int64_t row, int64_t row_end, const uint8_t *from) {
            const auto *src = reinterpret_cast<const double *>(from);
            if (ctx->triangle == Triangle::None) {
                unpack_contig_to_2d(src, row_end - row, c_inner, ldc, C + row * ldc);
                return;
            }
            for (int64_t i = row; i < row_end; ++i) {
                const auto [first, last] = triangle_row(ctx->triangle, i, c_inner);
                std::memcpy(C + i * ldc + first, src + (i - row) * c_inner + first,
                            static_cast<size_t>(last - first) * sizeof(double));
            }
        });
    if (!received) {
        ctx->wait_all_pieces();
        return CRTBLAS_ERR_VULKAN;
    }

    if (timing_out) {
        auto t_end = std::chrono::steady_clock::now();
        timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }
    return CRTBLAS_OK;
}

crtblas_status_t crtblas_dsyrk(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_uplo_t uplo,
    crtblas_trans_t trans,
    int64_t N, int64_t K,
    double alpha,
    const double *A, int64_t lda,
    double beta,
    double *C, int64_t ldc,
    crtblas_timing_t *timing_out)
{
    if (!ctx || (uplo != CRTBLAS_UPPER && uplo != CRTBLAS_LOWER) || ldc < N) return CRTBLAS_ERR_INVALID_ARG;
    const bool row_major = layout == CRTBLAS_ROW_MAJOR;
    ctx->triangle = row_major == (uplo == CRTBLAS_UPPER) ? Triangle::InnerFromOuter : Triangle::InnerUpToOuter;
    const crtblas_status_t rc =
        crtblas_dgemm(ctx, layout, trans, trans == CRTBLAS_NO_TRANS ? CRTBLAS_TRANS : CRTBLAS_NO_TRANS, N, N, K, alpha,
                      A, lda, A, lda, beta, C, ldc, timing_out);
    ctx->triangle = Triangle::None;
    return rc;
}

crtblas_status_t crtblas_dgemm_debug_sums(
    crtblas_ctx_t *ctx,
    int64_t M, int64_t N, int64_t K,
    const double *A, const double *B,
    int32_t *raw_sums_out,
    double *C_out,
    crtblas_timing_t *timing_out)
{
    if (!ctx) return CRTBLAS_ERR_INVALID_ARG;
    ctx->splitting = true; // never split: the sums of all elements must be in one buffer
    crtblas_status_t st = crtblas_dgemm(
        ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
        M, N, K, 1.0, A, K, B, N, 0.0, C_out, N, timing_out);
    ctx->splitting = false;
    if (st != CRTBLAS_OK || !raw_sums_out) return st;

    VkDeviceSize szSums = static_cast<VkDeviceSize>(kNumModuli) * M * sums_row_stride(static_cast<uint32_t>(N)) * sizeof(int32_t);
    if (!ctx->ensure_buf(ctx->h_stage_down, szSums, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
        return CRTBLAS_ERR_VULKAN;
    }
    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);
    VkBufferCopy cp{0, 0, szSums};
    vkCmdCopyBuffer(ctx->cmd, ctx->d_sums.buffer, ctx->h_stage_down.buffer, 1, &cp);
    vkEndCommandBuffer(ctx->cmd);
    if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;
    unpack_sums(static_cast<const int32_t *>(ctx->h_stage_down.mapped), kNumModuli, M, N, raw_sums_out);
    return CRTBLAS_OK;
}

crtblas_status_t crtblas_bench_resident(
    crtblas_ctx_t *ctx,
    int64_t M, int64_t N, int64_t K,
    const double *A, const double *B,
    double *C_out,
    int mode,
    int warmup_iters,
    int bench_iters,
    double *median_ms_out,
    crtblas_timing_t *last_timing_out)
{
    if (!ctx || !A || !B || M <= 0 || N <= 0 || K <= 0 || warmup_iters < 0 || bench_iters <= 0) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (mode != 0 && mode != 1) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (!ctx->check_limits(M, N, K, mode == 0)) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uN = static_cast<uint32_t>(N);
    uint32_t uK = static_cast<uint32_t>(K);
    int32_t P = choose_scale_bits(K);

    if (!ctx->alloc_or_reclaim([&] { return ctx->allocate_workspace(uM, uN, uK, mode == 0); })) {
        return CRTBLAS_ERR_VULKAN;
    }

    VkDeviceSize szA = static_cast<VkDeviceSize>(M) * K * sizeof(double);
    VkDeviceSize szB = static_cast<VkDeviceSize>(K) * N * sizeof(double);
    VkDeviceSize szC = static_cast<VkDeviceSize>(M) * N * sizeof(double);
    if (!ctx->ensure_buf(ctx->h_stage_up, szA + szB, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true)) {
        return CRTBLAS_ERR_VULKAN;
    }
    auto *up_ptr = static_cast<uint8_t *>(ctx->h_stage_up.mapped);
    std::memcpy(up_ptr, A, szA);
    std::memcpy(up_ptr + szA, B, szB);

    // Upload A and B once
    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);
    VkBufferCopy cA{0, 0, szA};
    VkBufferCopy cB{szA, 0, szB};
    vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->d_A.buffer, 1, &cA);
    vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->d_B.buffer, 1, &cB);
    vkEndCommandBuffer(ctx->cmd);
    if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(bench_iters));
    crtblas_timing_t last_t{};

    int total = warmup_iters + bench_iters;
    for (int it = 0; it < total; ++it) {
        vkResetCommandBuffer(ctx->cmd, 0);
        vkBeginCommandBuffer(ctx->cmd, &bi);
        if (mode == 0) {
            ctx->record_ozaki_compute(ctx->cmd, uM, uN, uK, uK, 1u, 1u, uN, uN, 1u, 1.0, 0.0, P, true);
        } else {
            if (ctx->timestamp_valid_bits > 0) {
                vkCmdResetQueryPool(ctx->cmd, ctx->query_pool, 0, 2);
                vkCmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->query_pool, 0);
            }
            vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_native.pipeline);
            NativeFp64PC pcn{uM, uN, uK, 0u};
            vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_native.layout,
                                    0, 1, &ctx->ds_native, 0, nullptr);
            vkCmdPushConstants(ctx->cmd, ctx->pipe_native.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcn), &pcn);
            vkCmdDispatch(ctx->cmd, (uN + 31u) / 32u, (uM + 31u) / 32u, 1);
            ctx->mem_barrier(ctx->cmd);
            if (ctx->timestamp_valid_bits > 0) {
                vkCmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->query_pool, 1);
            }
        }
        vkEndCommandBuffer(ctx->cmd);
        if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;

        crtblas_timing_t t{};
        if (mode == 0) {
            ctx->read_timestamps(&t);
        } else if (ctx->timestamp_valid_bits > 0) {
            uint64_t ts[2] = {};
            vkGetQueryPoolResults(ctx->device, ctx->query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            t.total_gpu_ms = static_cast<double>(ctx->ts_delta(ts[1], ts[0])) *
                             static_cast<double>(ctx->timestamp_period_ns) * 1e-6;
        }
        if (it >= warmup_iters) {
            samples.push_back(t.total_gpu_ms);
            last_t = t;
        }
    }

    if (C_out) {
        if (!ctx->ensure_buf(ctx->h_stage_down, szC, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
            return CRTBLAS_ERR_VULKAN;
        }
        vkResetCommandBuffer(ctx->cmd, 0);
        vkBeginCommandBuffer(ctx->cmd, &bi);
        VkBufferCopy rC{0, 0, szC};
        vkCmdCopyBuffer(ctx->cmd, ctx->d_C.buffer, ctx->h_stage_down.buffer, 1, &rC);
        vkEndCommandBuffer(ctx->cmd);
        if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;
        std::memcpy(C_out, ctx->h_stage_down.mapped, szC);
    }

    std::sort(samples.begin(), samples.end());
    if (median_ms_out) {
        size_t mid = samples.size() / 2;
        *median_ms_out = (samples.size() % 2 == 1)
                             ? samples[mid]
                             : 0.5 * (samples[mid - 1] + samples[mid]);
    }
    if (last_timing_out) *last_timing_out = last_t;
    return CRTBLAS_OK;
}

static void pack_2d_f128(const crtblas_f128_t *src, int64_t outer, int64_t inner, int64_t ld, crtblas_f128_t *dst) {
    if (ld == inner) {
        std::memcpy(dst, src, static_cast<size_t>(outer * inner) * sizeof(crtblas_f128_t));
    } else {
        for (int64_t i = 0; i < outer; ++i) {
            std::memcpy(dst + i * inner, src + i * ld, static_cast<size_t>(inner) * sizeof(crtblas_f128_t));
        }
    }
}

static void unpack_2d_f128(const crtblas_f128_t *src, int64_t outer, int64_t inner, int64_t ld, crtblas_f128_t *dst) {
    if (ld == inner) {
        std::memcpy(dst, src, static_cast<size_t>(outer * inner) * sizeof(crtblas_f128_t));
    } else {
        for (int64_t i = 0; i < outer; ++i) {
            std::memcpy(dst + i * ld, src + i * inner, static_cast<size_t>(inner) * sizeof(crtblas_f128_t));
        }
    }
}

crtblas_status_t crtblas_qgemm(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    crtblas_f128_t alpha,
    const crtblas_f128_t *A, int64_t lda,
    const crtblas_f128_t *B, int64_t ldb,
    crtblas_f128_t beta,
    crtblas_f128_t *C, int64_t ldc,
    crtblas_timing_t *timing_out)
{
    if (!ctx || !A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if ((layout != CRTBLAS_ROW_MAJOR && layout != CRTBLAS_COL_MAJOR) ||
        (transa != CRTBLAS_NO_TRANS && transa != CRTBLAS_TRANS && transa != CRTBLAS_CONJ_TRANS) ||
        (transb != CRTBLAS_NO_TRANS && transb != CRTBLAS_TRANS && transb != CRTBLAS_CONJ_TRANS)) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (!f128_is_finite(alpha) || !f128_is_finite(beta)) {
        return CRTBLAS_ERR_FALLBACK;
    }

    auto t_start = std::chrono::steady_clock::now();
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));

    bool row_major = (layout == CRTBLAS_ROW_MAJOR);
    bool ta = (transa != CRTBLAS_NO_TRANS);
    bool tb = (transb != CRTBLAS_NO_TRANS);

    int64_t a_outer = row_major ? (ta ? K : M) : (ta ? M : K);
    int64_t a_inner = row_major ? (ta ? M : K) : (ta ? K : M);
    int64_t b_outer = row_major ? (tb ? N : K) : (tb ? K : N);
    int64_t b_inner = row_major ? (tb ? K : N) : (tb ? N : K);
    int64_t c_outer = row_major ? M : N;
    int64_t c_inner = row_major ? N : M;

    if (lda < a_inner || ldb < b_inner || ldc < c_inner) {
        return CRTBLAS_ERR_INVALID_ARG;
    }

    if (f128_is_zero(alpha)) {
        __float128 bq = to_q(beta);
        crtblas_f128_t z{0ull, 0ull};
        for (int64_t i = 0; i < c_outer; ++i) {
            crtblas_f128_t *row = C + i * ldc;
            if (f128_is_zero(beta)) {
                for (int64_t j = 0; j < c_inner; ++j) row[j] = z;
            } else if (!f128_is_pos_one(beta)) {
                for (int64_t j = 0; j < c_inner; ++j) row[j] = from_q(to_q(row[j]) * bq);
            }
        }
        if (timing_out) {
            auto t_end = std::chrono::steady_clock::now();
            timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
        return CRTBLAS_OK;
    }

    auto split = [&]() -> crtblas_status_t {
        const HostGemm<crtblas_f128_t> g{layout, ta, tb, M, N, K, A, lda, B, ldb, C, ldc, f128_is_zero(beta), timing_out};
        return split_gemm(
            ctx, g, false,
            [&](int64_t m, int64_t n) { return ctx->fits(m, n, K, kNumModuliF128, sizeof(crtblas_f128_t)); },
            [&](const crtblas_f128_t *a, const crtblas_f128_t *b, crtblas_f128_t *c, int64_t c_ld, int64_t m, int64_t n,
                crtblas_timing_t *t) {
                return crtblas_qgemm(ctx, layout, transa, transb, m, n, K, alpha, a, lda, b, ldb, beta, c, c_ld, t);
            });
    };
    if (ctx->splitting) {
        if (!ctx->check_limits_n(M, N, K, true, kNumModuliF128, sizeof(crtblas_f128_t))) return CRTBLAS_ERR_FALLBACK;
    } else {
        ctx->out_of_memory = false;
        if (!ctx->fits(M, N, K, kNumModuliF128, sizeof(crtblas_f128_t))) return split();
    }

    uint32_t a_sr = (row_major != ta) ? static_cast<uint32_t>(K) : 1u;
    uint32_t a_sk = (row_major != ta) ? 1u : static_cast<uint32_t>(M);
    uint32_t b_sr = (row_major != tb) ? 1u : static_cast<uint32_t>(K);
    uint32_t b_sk = (row_major != tb) ? static_cast<uint32_t>(N) : 1u;
    uint32_t c_sr = row_major ? static_cast<uint32_t>(N) : 1u;
    uint32_t c_sc = row_major ? 1u : static_cast<uint32_t>(M);

    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uN = static_cast<uint32_t>(N);
    uint32_t uK = static_cast<uint32_t>(K);
    int32_t P = choose_scale_bits_f128(K);

    VkDeviceSize szA = static_cast<VkDeviceSize>(M) * K * sizeof(crtblas_f128_t);
    VkDeviceSize szB = static_cast<VkDeviceSize>(K) * N * sizeof(crtblas_f128_t);
    VkDeviceSize szC = static_cast<VkDeviceSize>(M) * N * sizeof(crtblas_f128_t);

    if (!ctx->alloc_or_reclaim([&] {
            return ctx->allocate_workspace_n(uM, uN, uK, true, kNumModuliF128, sizeof(crtblas_f128_t)) &&
                   ctx->ensure_staging((ctx->d_A.mapped ? 0 : szA) + (ctx->d_B.mapped ? 0 : szB), szC + 16);
        })) {
        return ctx->splitting ? CRTBLAS_ERR_VULKAN : split();
    }

    bool direct_gpu = f128_is_zero(beta) && (f128_is_pos_one(alpha) || f128_is_neg_one(alpha));
    uint32_t negate_out = (direct_gpu && f128_is_neg_one(alpha)) ? 1u : 0u;

    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);

    auto upload = [&, offset = VkDeviceSize{0}](const VkBuf &dst, const crtblas_f128_t *src, int64_t outer,
                                                int64_t inner, int64_t ld) mutable {
        return ctx->upload(dst, outer, inner * sizeof(crtblas_f128_t), offset,
                           [&](int64_t first, int64_t last, uint8_t *to) {
            pack_2d_f128(src + first * ld, last - first, inner, ld, reinterpret_cast<crtblas_f128_t *>(to));
        });
    };
    if (!upload(ctx->d_A, A, a_outer, a_inner, lda) || !upload(ctx->d_B, B, b_outer, b_inner, ldb)) {
        ctx->wait_all_pieces();
        return CRTBLAS_ERR_VULKAN;
    }
    ctx->mem_barrier(ctx->cmd);

    ctx->record_ozaki_f128_compute(ctx->cmd, uM, uN, uK, a_sr, a_sk, b_sr, b_sk, c_sr, c_sc,
                                   P, negate_out, true);

    const VkDeviceSize c_row_bytes = static_cast<VkDeviceSize>(c_inner) * sizeof(crtblas_f128_t);
    uint32_t flags[4] = {};
    if (!ctx->run_and_download(c_outer, c_row_bytes, flags)) {
        ctx->wait_all_pieces();
        return CRTBLAS_ERR_VULKAN;
    }

    if (timing_out) {
        ctx->read_timestamps(timing_out);
        timing_out->flags = flags[0];
        timing_out->max_spread = flags[1];
    }

    uint32_t eff_spread = ctx->effective_max_spread(P, true);
    if (const crtblas_status_t rc = ctx->verdict(flags[0], eff_spread); rc != CRTBLAS_OK) {
        ctx->wait_all_pieces();
        if (timing_out) {
            auto t_end = std::chrono::steady_clock::now();
            timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
        return rc;
    }

    const bool beta_zero = f128_is_zero(beta);
    const bool received = ctx->finish_download(
        c_outer, c_row_bytes, !beta_zero, [&](int64_t row, int64_t row_end, const uint8_t *from) {
            const auto *gpu_res = reinterpret_cast<const crtblas_f128_t *>(from);
            if (direct_gpu) {
                unpack_2d_f128(gpu_res, row_end - row, c_inner, ldc, C + row * ldc);
                return;
            }
            const __float128 aq = to_q(alpha);
            const __float128 bq = to_q(beta);
            for (int64_t i = row; i < row_end; ++i) {
                const crtblas_f128_t *srow = gpu_res + (i - row) * c_inner;
                crtblas_f128_t *drow = C + i * ldc;
                if (beta_zero) {
                    for (int64_t j = 0; j < c_inner; ++j) drow[j] = from_q(aq * to_q(srow[j]));
                } else {
                    for (int64_t j = 0; j < c_inner; ++j) drow[j] = from_q(aq * to_q(srow[j]) + bq * to_q(drow[j]));
                }
            }
        });
    if (!received) {
        ctx->wait_all_pieces();
        return CRTBLAS_ERR_VULKAN;
    }

    if (timing_out) {
        auto t_end = std::chrono::steady_clock::now();
        timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }
    return CRTBLAS_OK;
}

crtblas_status_t crtblas_qgemm_debug_sums(
    crtblas_ctx_t *ctx,
    int64_t M, int64_t N, int64_t K,
    const crtblas_f128_t *A, const crtblas_f128_t *B,
    int32_t *raw_sums_out,
    crtblas_f128_t *C_out,
    crtblas_timing_t *timing_out)
{
    crtblas_f128_t one{0ull, 0x3FFF000000000000ull};
    crtblas_f128_t zero{0ull, 0ull};
    if (!ctx) return CRTBLAS_ERR_INVALID_ARG;
    ctx->splitting = true; // see crtblas_dgemm_debug_sums
    crtblas_status_t st = crtblas_qgemm(
        ctx, CRTBLAS_ROW_MAJOR, CRTBLAS_NO_TRANS, CRTBLAS_NO_TRANS,
        M, N, K, one, A, K, B, N, zero, C_out, N, timing_out);
    ctx->splitting = false;
    if (st != CRTBLAS_OK || !raw_sums_out) return st;

    VkDeviceSize szSums = static_cast<VkDeviceSize>(kNumModuliF128) * M * sums_row_stride(static_cast<uint32_t>(N)) * sizeof(int32_t);
    if (!ctx->ensure_buf(ctx->h_stage_down, szSums, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
        return CRTBLAS_ERR_VULKAN;
    }
    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);
    VkBufferCopy cp{0, 0, szSums};
    vkCmdCopyBuffer(ctx->cmd, ctx->d_sums.buffer, ctx->h_stage_down.buffer, 1, &cp);
    vkEndCommandBuffer(ctx->cmd);
    if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;
    unpack_sums(static_cast<const int32_t *>(ctx->h_stage_down.mapped), kNumModuliF128, M, N, raw_sums_out);
    return CRTBLAS_OK;
}

crtblas_status_t crtblas_bench_qgemm_resident(
    crtblas_ctx_t *ctx,
    int64_t M, int64_t N, int64_t K,
    const crtblas_f128_t *A, const crtblas_f128_t *B,
    crtblas_f128_t *C_out,
    int warmup_iters,
    int bench_iters,
    double *median_ms_out,
    crtblas_timing_t *last_timing_out)
{
    if (!ctx || !A || !B || M <= 0 || N <= 0 || K <= 0 || warmup_iters < 0 || bench_iters <= 0) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (!ctx->check_limits_n(M, N, K, true, kNumModuliF128, sizeof(crtblas_f128_t))) {
        return CRTBLAS_ERR_INVALID_ARG;
    }

    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uN = static_cast<uint32_t>(N);
    uint32_t uK = static_cast<uint32_t>(K);
    int32_t P = choose_scale_bits_f128(K);

    if (!ctx->alloc_or_reclaim([&] {
            return ctx->allocate_workspace_n(uM, uN, uK, true, kNumModuliF128, sizeof(crtblas_f128_t));
        })) {
        return CRTBLAS_ERR_VULKAN;
    }

    VkDeviceSize szA = static_cast<VkDeviceSize>(M) * K * sizeof(crtblas_f128_t);
    VkDeviceSize szB = static_cast<VkDeviceSize>(K) * N * sizeof(crtblas_f128_t);
    VkDeviceSize szC = static_cast<VkDeviceSize>(M) * N * sizeof(crtblas_f128_t);
    if (!ctx->ensure_buf(ctx->h_stage_up, szA + szB, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true)) {
        return CRTBLAS_ERR_VULKAN;
    }
    auto *up_ptr = static_cast<uint8_t *>(ctx->h_stage_up.mapped);
    std::memcpy(up_ptr, A, szA);
    std::memcpy(up_ptr + szA, B, szB);

    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);
    VkBufferCopy cA{0, 0, szA};
    VkBufferCopy cB{szA, 0, szB};
    vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->d_A.buffer, 1, &cA);
    vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->d_B.buffer, 1, &cB);
    vkEndCommandBuffer(ctx->cmd);
    if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(bench_iters));
    crtblas_timing_t last_t{};

    for (int it = 0; it < warmup_iters + bench_iters; ++it) {
        vkResetCommandBuffer(ctx->cmd, 0);
        vkBeginCommandBuffer(ctx->cmd, &bi);
        ctx->record_ozaki_f128_compute(ctx->cmd, uM, uN, uK, uK, 1u, 1u, uN, uN, 1u, P, 0u, true);
        vkEndCommandBuffer(ctx->cmd);
        if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;

        crtblas_timing_t t{};
        ctx->read_timestamps(&t);
        if (it >= warmup_iters) {
            samples.push_back(t.total_gpu_ms);
            last_t = t;
        }
    }

    if (C_out) {
        if (!ctx->ensure_buf(ctx->h_stage_down, szC, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
            return CRTBLAS_ERR_VULKAN;
        }
        vkResetCommandBuffer(ctx->cmd, 0);
        vkBeginCommandBuffer(ctx->cmd, &bi);
        VkBufferCopy rC{0, 0, szC};
        vkCmdCopyBuffer(ctx->cmd, ctx->d_C.buffer, ctx->h_stage_down.buffer, 1, &rC);
        vkEndCommandBuffer(ctx->cmd);
        if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;
        std::memcpy(C_out, ctx->h_stage_down.mapped, szC);
    }

    std::sort(samples.begin(), samples.end());
    if (median_ms_out) {
        size_t mid = samples.size() / 2;
        *median_ms_out = (samples.size() % 2 == 1)
                             ? samples[mid]
                             : 0.5 * (samples[mid - 1] + samples[mid]);
    }
    if (last_timing_out) *last_timing_out = last_t;
    return CRTBLAS_OK;
}

} // extern "C"

struct crtblas_buf {
    crtblas_ctx_t *owner = nullptr;
    VkBuf vk;
    size_t requested_bytes = 0;
};

static bool check_dev_buf_bounds(const crtblas_buf_t *buf, int64_t outer, int64_t inner,
                                 int64_t ld, uint64_t elem_bytes) {
    if (!buf || outer <= 0 || inner <= 0 || ld < inner || ld > UINT32_MAX) return false;
    uint64_t u_outer = static_cast<uint64_t>(outer);
    uint64_t u_inner = static_cast<uint64_t>(inner);
    uint64_t u_ld    = static_cast<uint64_t>(ld);
    if ((u_outer - 1ull) > (UINT64_MAX - u_inner) / u_ld) return false;
    uint64_t req_elems = (u_outer - 1ull) * u_ld + u_inner;
    if (req_elems > UINT32_MAX) return false;
    return req_elems <= static_cast<uint64_t>(buf->requested_bytes) / elem_bytes;
}

namespace crtblas_residues {

struct PushConstants {
    uint32_t N, J, P, first;
};

static void begin(crtblas_ctx_t *ctx) {
    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);
}

static bool submit(crtblas_ctx_t *ctx) {
    vkEndCommandBuffer(ctx->cmd);
    return ctx->submit_and_wait();
}

static void dispatch(crtblas_ctx_t *ctx, const PipelineObj &pipe, VkDescriptorSet ds, const PushConstants &pc,
                     uint32_t x, uint32_t y) {
    vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(ctx->cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(ctx->cmd, x, y, 1);
    ctx->mem_barrier(ctx->cmd);
}

static bool create(crtblas_ctx_t *ctx, PipelineObj &pipe, VkDescriptorSet &ds, const uint32_t *code, size_t size,
                   uint32_t bindings, const VkSpecializationInfo *constants) {
    if (pipe.pipeline) return true;
    if (ctx->create_pipeline(pipe, code, size, bindings, sizeof(PushConstants), constants)) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = ctx->desc_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &pipe.dsl;
        if (vkAllocateDescriptorSets(ctx->device, &ai, &ds) == VK_SUCCESS) return true;
        ds = VK_NULL_HANDLE;
    }
    ctx->destroy_pipeline(pipe);
    return false;
}

bool prepare(crtblas_ctx_t *ctx, uint32_t words, uint32_t P, uint32_t Q, const Buffers &b) {
    const uint32_t constants[3] = {words, P, Q};
    if (std::memcmp(constants, ctx->residues_constants, sizeof constants) != 0) {
        if (ctx->ds_residues_solve) { // cannot be updated any more once its layout is destroyed
            vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &ctx->ds_residues_solve);
            ctx->ds_residues_solve = VK_NULL_HANDLE;
        }
        ctx->destroy_pipeline(ctx->pipe_residues_solve);
        std::memcpy(ctx->residues_constants, constants, sizeof constants);
    }
    const VkSpecializationMapEntry entries[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
    const VkSpecializationInfo info{3, entries, sizeof constants, constants};
    if (!create(ctx, ctx->pipe_residues, ctx->ds_residues, crtblas_spv::residue_syrk_words,
                crtblas_spv::residue_syrk_size, 3, nullptr) ||
        !create(ctx, ctx->pipe_residues_solve, ctx->ds_residues_solve, crtblas_spv::residue_solve_words,
                crtblas_spv::residue_solve_size, 4, &info)) {
        return false;
    }
    ctx->bind_buffers(ctx->ds_residues, {b.residues->vk.buffer, b.tables->vk.buffer, b.sums->vk.buffer});
    ctx->bind_buffers(ctx->ds_residues_solve,
                      {b.residues->vk.buffer, b.tables->vk.buffer, b.sums->vk.buffer, b.block->vk.buffer});
    return true;
}

void *staging(crtblas_ctx_t *ctx, size_t bytes) {
    return ctx->ensure_buf(ctx->h_stage_up, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true)
               ? ctx->h_stage_up.mapped
               : nullptr;
}

static bool download_buffer(crtblas_ctx_t *ctx, VkDeviceSize bytes) {
    return ctx->ensure_buf(ctx->h_stage_down, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
}

const uint32_t *products(crtblas_ctx_t *ctx, const Buffers &b, uint32_t N, uint32_t J, uint32_t P) {
    const uint32_t rows = N - 64 * J;
    const VkDeviceSize plane = VkDeviceSize(rows) * 64 * 4, part = 64 * 64 * 4; // the sums for one prime
    if (rows / 64 > ctx->max_wg_count[1] || P > ctx->max_wg_count[0] || !download_buffer(ctx, part * P)) return nullptr;
    // Systems stop programs that keep the GPU busy for some seconds, so large steps are divided
    const uint64_t products_per_prime = uint64_t(rows) * 64 * 64 * J;
    const uint32_t step = uint32_t(std::max<uint64_t>(1, std::min<uint64_t>(P, (1ull << 33) / products_per_prime)));
    for (uint32_t first = 0; first < P; first += step) {
        const uint32_t count = std::min(step, P - first);
        begin(ctx);
        dispatch(ctx, ctx->pipe_residues, ctx->ds_residues, {N, J, P, first}, count, rows / 64);
        std::vector<VkBufferCopy> regions;
        for (uint32_t c = first; c < first + count; ++c) regions.push_back({plane * c, part * c, part});
        vkCmdCopyBuffer(ctx->cmd, b.sums->vk.buffer, ctx->h_stage_down.buffer, count, regions.data());
        if (!submit(ctx)) return nullptr;
    }
    return static_cast<const uint32_t *>(ctx->h_stage_down.mapped);
}

const void *finish(crtblas_ctx_t *ctx, const Buffers &b, uint32_t N, uint32_t J, uint32_t P, size_t bytes,
                   size_t result_bytes) {
    const uint32_t rows = N - 64 * (J + 1);
    if (rows > ctx->max_wg_count[0] || !download_buffer(ctx, result_bytes + 4)) return nullptr;
    begin(ctx);
    const VkBufferCopy up{0, 0, bytes}, down[2] = {{0, 0, result_bytes}, {bytes - 4, result_bytes, 4}};
    vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, b.block->vk.buffer, 1, &up);
    ctx->mem_barrier(ctx->cmd);
    dispatch(ctx, ctx->pipe_residues_solve, ctx->ds_residues_solve, {N, J, P, 0}, rows, 1);
    vkCmdCopyBuffer(ctx->cmd, b.block->vk.buffer, ctx->h_stage_down.buffer, 2, down);
    return submit(ctx) ? ctx->h_stage_down.mapped : nullptr;
}

} // namespace crtblas_residues

extern "C" {

crtblas_buf_t *crtblas_buf_alloc(crtblas_ctx_t *ctx, size_t bytes) {
    if (!ctx || bytes == 0) return nullptr;
    uint64_t lim = std::min(ctx->max_storage_buffer_range, ctx->max_mem_alloc_size);
    if (static_cast<uint64_t>(bytes) > lim) return nullptr;

    VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    auto *buf = new (std::nothrow) crtblas_buf();
    if (!buf) return nullptr;
    buf->owner = ctx;
    buf->requested_bytes = bytes;
    if (!ctx->ensure_buf(buf->vk, static_cast<VkDeviceSize>(bytes), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        ctx->release_cached_buffers();
        if (ctx->ensure_buf(buf->vk, static_cast<VkDeviceSize>(bytes), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            return buf;
        }
        delete buf;
        return nullptr;
    }
    return buf;
}

void crtblas_buf_free(crtblas_ctx_t *ctx, crtblas_buf_t *buf) {
    if (!ctx || !buf || buf->owner != ctx) return;
    ctx->destroy_buf(buf->vk);
    buf->owner = nullptr;
    buf->requested_bytes = 0;
    delete buf;
}

size_t crtblas_buf_size(const crtblas_buf_t *buf) {
    return buf ? buf->requested_bytes : 0;
}

crtblas_status_t crtblas_buf_upload(
    crtblas_ctx_t *ctx,
    crtblas_buf_t *dst,
    size_t offset,
    const void *src,
    size_t bytes)
{
    if (!ctx || !dst || dst->owner != ctx) return CRTBLAS_ERR_INVALID_ARG;
    if (offset > dst->requested_bytes || bytes > dst->requested_bytes - offset) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (bytes == 0) return CRTBLAS_OK;
    if (!src) return CRTBLAS_ERR_INVALID_ARG;

    VkDeviceSize sz = static_cast<VkDeviceSize>(bytes);
    if (!ctx->ensure_buf(ctx->h_stage_up, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true)) {
        return CRTBLAS_ERR_VULKAN;
    }
    std::memcpy(ctx->h_stage_up.mapped, src, bytes);

    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);
    VkBufferCopy cp{0, static_cast<VkDeviceSize>(offset), sz};
    vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, dst->vk.buffer, 1, &cp);
    vkEndCommandBuffer(ctx->cmd);
    return ctx->submit_and_wait() ? CRTBLAS_OK : CRTBLAS_ERR_VULKAN;
}

crtblas_status_t crtblas_buf_download(
    crtblas_ctx_t *ctx,
    const crtblas_buf_t *src,
    size_t offset,
    void *dst,
    size_t bytes)
{
    if (!ctx || !src || src->owner != ctx) return CRTBLAS_ERR_INVALID_ARG;
    if (offset > src->requested_bytes || bytes > src->requested_bytes - offset) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (bytes == 0) return CRTBLAS_OK;
    if (!dst) return CRTBLAS_ERR_INVALID_ARG;

    VkDeviceSize sz = static_cast<VkDeviceSize>(bytes);
    if (!ctx->ensure_buf(ctx->h_stage_down, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
        return CRTBLAS_ERR_VULKAN;
    }

    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);
    VkBufferCopy cp{static_cast<VkDeviceSize>(offset), 0, sz};
    vkCmdCopyBuffer(ctx->cmd, src->vk.buffer, ctx->h_stage_down.buffer, 1, &cp);
    vkEndCommandBuffer(ctx->cmd);
    if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;
    std::memcpy(dst, ctx->h_stage_down.mapped, bytes);
    return CRTBLAS_OK;
}

crtblas_status_t crtblas_dgemm_dev(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    double alpha,
    const crtblas_buf_t *A, int64_t lda,
    const crtblas_buf_t *B, int64_t ldb,
    double beta,
    crtblas_buf_t *C, int64_t ldc,
    crtblas_timing_t *timing_out)
{
    if (!ctx || !A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (A->owner != ctx || B->owner != ctx || C->owner != ctx) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (C == A || C == B) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if ((layout != CRTBLAS_ROW_MAJOR && layout != CRTBLAS_COL_MAJOR) ||
        (transa != CRTBLAS_NO_TRANS && transa != CRTBLAS_TRANS && transa != CRTBLAS_CONJ_TRANS) ||
        (transb != CRTBLAS_NO_TRANS && transb != CRTBLAS_TRANS && transb != CRTBLAS_CONJ_TRANS)) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return CRTBLAS_ERR_FALLBACK;
    }

    auto t_start = std::chrono::steady_clock::now();
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));

    bool row_major = (layout == CRTBLAS_ROW_MAJOR);
    bool ta = (transa != CRTBLAS_NO_TRANS);
    bool tb = (transb != CRTBLAS_NO_TRANS);

    int64_t a_outer = row_major ? (ta ? K : M) : (ta ? M : K);
    int64_t a_inner = row_major ? (ta ? M : K) : (ta ? K : M);
    int64_t b_outer = row_major ? (tb ? N : K) : (tb ? K : N);
    int64_t b_inner = row_major ? (tb ? K : N) : (tb ? N : K);
    int64_t c_outer = row_major ? M : N;
    int64_t c_inner = row_major ? N : M;

    if (!check_dev_buf_bounds(A, a_outer, a_inner, lda, sizeof(double)) ||
        !check_dev_buf_bounds(B, b_outer, b_inner, ldb, sizeof(double)) ||
        !check_dev_buf_bounds(C, c_outer, c_inner, ldc, sizeof(double))) {
        return CRTBLAS_ERR_INVALID_ARG;
    }

    // BLAS spec: alpha == 0.0 must not read A or B (avoids 0.0 * Inf = NaN)
    if (alpha == 0.0) {
        if (beta == 1.0) {
            // C unchanged
        } else if (beta == 0.0 && ldc == c_inner) {
            VkDeviceSize fill_sz = static_cast<VkDeviceSize>(c_outer) * static_cast<VkDeviceSize>(c_inner) * sizeof(double);
            vkResetCommandBuffer(ctx->cmd, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(ctx->cmd, &bi);
            vkCmdFillBuffer(ctx->cmd, C->vk.buffer, 0, fill_sz, 0u);
            vkEndCommandBuffer(ctx->cmd);
            if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;
        } else {
            size_t total_elems = static_cast<size_t>((c_outer - 1) * ldc + c_inner);
            size_t total_bytes = total_elems * sizeof(double);
            std::vector<double> tmp(total_elems);
            crtblas_status_t rc = crtblas_buf_download(ctx, C, 0, tmp.data(), total_bytes);
            if (rc != CRTBLAS_OK) return rc;
            for (int64_t i = 0; i < c_outer; ++i) {
                double *row = tmp.data() + i * ldc;
                if (beta == 0.0) {
                    for (int64_t j = 0; j < c_inner; ++j) row[j] = 0.0;
                } else {
                    for (int64_t j = 0; j < c_inner; ++j) row[j] *= beta;
                }
            }
            rc = crtblas_buf_upload(ctx, C, 0, tmp.data(), total_bytes);
            if (rc != CRTBLAS_OK) return rc;
        }
        if (timing_out) {
            auto t_end = std::chrono::steady_clock::now();
            timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
        return CRTBLAS_OK;
    }

    if (!ctx->check_limits(M, N, K, true)) {
        return CRTBLAS_ERR_FALLBACK;
    }

    uint32_t a_sr = (row_major != ta) ? static_cast<uint32_t>(lda) : 1u;
    uint32_t a_sk = (row_major != ta) ? 1u : static_cast<uint32_t>(lda);
    uint32_t b_sr = (row_major != tb) ? 1u : static_cast<uint32_t>(ldb);
    uint32_t b_sk = (row_major != tb) ? static_cast<uint32_t>(ldb) : 1u;
    uint32_t c_sr = row_major ? static_cast<uint32_t>(ldc) : 1u;
    uint32_t c_sc = row_major ? 1u : static_cast<uint32_t>(ldc);

    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uN = static_cast<uint32_t>(N);
    uint32_t uK = static_cast<uint32_t>(K);
    int32_t P = choose_scale_bits(K);

    const bool symmetric = A == B && lda == ldb && ta != tb && M == N; // see crtblas_dgemm
    if (!ctx->allocate_ozaki_scratch(uM, uN, uK, ctx->fp64_channels(M, N, K), true, symmetric)) {
        return CRTBLAS_ERR_VULKAN;
    }
    ctx->bind_ozaki_buffers(kNumModuli, A->vk.buffer, B->vk.buffer, C->vk.buffer, symmetric);

    if (!ctx->ensure_buf(ctx->h_stage_down, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
        return CRTBLAS_ERR_VULKAN;
    }

    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);

    ctx->record_ozaki_compute(ctx->cmd, uM, uN, uK, a_sr, a_sk, b_sr, b_sk, c_sr, c_sc,
                              alpha, beta, P, true, symmetric);

    VkBufferCopy rF{0, 0, 16};
    vkCmdCopyBuffer(ctx->cmd, ctx->d_flags.buffer, ctx->h_stage_down.buffer, 1, &rF);

    vkEndCommandBuffer(ctx->cmd);
    if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;

    uint32_t flags[4] = {};
    ctx->read_flags(ctx->h_stage_down.mapped, flags);

    if (timing_out) {
        ctx->read_timestamps(timing_out);
        timing_out->flags = flags[0];
        timing_out->max_spread = flags[1];
        auto t_end = std::chrono::steady_clock::now();
        timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }

    uint32_t eff_spread = ctx->effective_max_spread(P, false);
    if (const crtblas_status_t rc = ctx->verdict(flags[0], eff_spread); rc != CRTBLAS_OK) {
        return rc;
    }
    return CRTBLAS_OK;
}

crtblas_status_t crtblas_qgemm_dev(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    crtblas_f128_t alpha,
    const crtblas_buf_t *A, int64_t lda,
    const crtblas_buf_t *B, int64_t ldb,
    crtblas_f128_t beta,
    crtblas_buf_t *C, int64_t ldc,
    crtblas_timing_t *timing_out)
{
    if (!ctx || !A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (A->owner != ctx || B->owner != ctx || C->owner != ctx) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (C == A || C == B) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if ((layout != CRTBLAS_ROW_MAJOR && layout != CRTBLAS_COL_MAJOR) ||
        (transa != CRTBLAS_NO_TRANS && transa != CRTBLAS_TRANS && transa != CRTBLAS_CONJ_TRANS) ||
        (transb != CRTBLAS_NO_TRANS && transb != CRTBLAS_TRANS && transb != CRTBLAS_CONJ_TRANS)) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (!f128_is_finite(alpha) || !f128_is_finite(beta)) {
        return CRTBLAS_ERR_FALLBACK;
    }

    auto t_start = std::chrono::steady_clock::now();
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));

    bool row_major = (layout == CRTBLAS_ROW_MAJOR);
    bool ta = (transa != CRTBLAS_NO_TRANS);
    bool tb = (transb != CRTBLAS_NO_TRANS);

    int64_t a_outer = row_major ? (ta ? K : M) : (ta ? M : K);
    int64_t a_inner = row_major ? (ta ? M : K) : (ta ? K : M);
    int64_t b_outer = row_major ? (tb ? N : K) : (tb ? K : N);
    int64_t b_inner = row_major ? (tb ? K : N) : (tb ? N : K);
    int64_t c_outer = row_major ? M : N;
    int64_t c_inner = row_major ? N : M;

    if (!check_dev_buf_bounds(A, a_outer, a_inner, lda, sizeof(crtblas_f128_t)) ||
        !check_dev_buf_bounds(B, b_outer, b_inner, ldb, sizeof(crtblas_f128_t)) ||
        !check_dev_buf_bounds(C, c_outer, c_inner, ldc, sizeof(crtblas_f128_t))) {
        return CRTBLAS_ERR_INVALID_ARG;
    }

    if (f128_is_zero(alpha)) {
        if (f128_is_pos_one(beta)) {
            // C unchanged
        } else if (f128_is_zero(beta) && ldc == c_inner) {
            VkDeviceSize fill_sz =
                static_cast<VkDeviceSize>(c_outer) * static_cast<VkDeviceSize>(c_inner) * sizeof(crtblas_f128_t);
            vkResetCommandBuffer(ctx->cmd, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(ctx->cmd, &bi);
            vkCmdFillBuffer(ctx->cmd, C->vk.buffer, 0, fill_sz, 0u);
            vkEndCommandBuffer(ctx->cmd);
            if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;
        } else if (f128_is_zero(beta)) {
            size_t total_elems = static_cast<size_t>((c_outer - 1) * ldc + c_inner);
            size_t total_bytes = total_elems * sizeof(crtblas_f128_t);
            std::vector<crtblas_f128_t> tmp(total_elems);
            crtblas_status_t rc = crtblas_buf_download(ctx, C, 0, tmp.data(), total_bytes);
            if (rc != CRTBLAS_OK) return rc;
            crtblas_f128_t z{0ull, 0ull};
            for (int64_t i = 0; i < c_outer; ++i) {
                crtblas_f128_t *row = tmp.data() + i * ldc;
                for (int64_t j = 0; j < c_inner; ++j) row[j] = z;
            }
            rc = crtblas_buf_upload(ctx, C, 0, tmp.data(), total_bytes);
            if (rc != CRTBLAS_OK) return rc;
        } else {
            return CRTBLAS_ERR_INVALID_ARG;
        }
        if (timing_out) {
            auto t_end = std::chrono::steady_clock::now();
            timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
        return CRTBLAS_OK;
    }

    if (!f128_is_zero(beta) || (!f128_is_pos_one(alpha) && !f128_is_neg_one(alpha))) {
        return CRTBLAS_ERR_INVALID_ARG;
    }

    if (!ctx->check_limits_n(M, N, K, true, kNumModuliF128, sizeof(crtblas_f128_t))) {
        return CRTBLAS_ERR_FALLBACK;
    }

    uint32_t a_sr = (row_major != ta) ? static_cast<uint32_t>(lda) : 1u;
    uint32_t a_sk = (row_major != ta) ? 1u : static_cast<uint32_t>(lda);
    uint32_t b_sr = (row_major != tb) ? 1u : static_cast<uint32_t>(ldb);
    uint32_t b_sk = (row_major != tb) ? static_cast<uint32_t>(ldb) : 1u;
    uint32_t c_sr = row_major ? static_cast<uint32_t>(ldc) : 1u;
    uint32_t c_sc = row_major ? 1u : static_cast<uint32_t>(ldc);

    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uN = static_cast<uint32_t>(N);
    uint32_t uK = static_cast<uint32_t>(K);
    int32_t P = choose_scale_bits_f128(K);

    if (!ctx->allocate_ozaki_scratch(uM, uN, uK, kNumModuliF128, true)) {
        return CRTBLAS_ERR_VULKAN;
    }
    ctx->bind_ozaki_buffers(kNumModuliF128, A->vk.buffer, B->vk.buffer, C->vk.buffer);

    if (!ctx->ensure_buf(ctx->h_stage_down, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
        return CRTBLAS_ERR_VULKAN;
    }

    uint32_t negate_out = f128_is_neg_one(alpha) ? 1u : 0u;

    vkResetCommandBuffer(ctx->cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd, &bi);

    ctx->record_ozaki_f128_compute(ctx->cmd, uM, uN, uK, a_sr, a_sk, b_sr, b_sk, c_sr, c_sc,
                                   P, negate_out, true);

    VkBufferCopy rF{0, 0, 16};
    vkCmdCopyBuffer(ctx->cmd, ctx->d_flags.buffer, ctx->h_stage_down.buffer, 1, &rF);

    vkEndCommandBuffer(ctx->cmd);
    if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;

    uint32_t flags[4] = {};
    ctx->read_flags(ctx->h_stage_down.mapped, flags);

    if (timing_out) {
        ctx->read_timestamps(timing_out);
        timing_out->flags = flags[0];
        timing_out->max_spread = flags[1];
        auto t_end = std::chrono::steady_clock::now();
        timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }

    uint32_t eff_spread = ctx->effective_max_spread(P, true);
    if (const crtblas_status_t rc = ctx->verdict(flags[0], eff_spread); rc != CRTBLAS_OK) {
        return rc;
    }
    return CRTBLAS_OK;
}

static void deinterleave_2d_c128(const crtblas_c128_t *src, int64_t outer, int64_t inner, int64_t ld,
                                 bool conj, double *dst_re, double *dst_im, int64_t dst_ld) {
    if (conj) {
        for (int64_t i = 0; i < outer; ++i) {
            const crtblas_c128_t *row = src + i * ld;
            double *orow = dst_re + i * dst_ld;
            double *irow = dst_im + i * dst_ld;
            for (int64_t j = 0; j < inner; ++j) {
                orow[j] = row[j].re;
                irow[j] = -row[j].im;
            }
        }
    } else {
        for (int64_t i = 0; i < outer; ++i) {
            const crtblas_c128_t *row = src + i * ld;
            double *orow = dst_re + i * dst_ld;
            double *irow = dst_im + i * dst_ld;
            for (int64_t j = 0; j < inner; ++j) {
                orow[j] = row[j].re;
                irow[j] = row[j].im;
            }
        }
    }
}

crtblas_status_t crtblas_zgemm(
    crtblas_ctx_t *ctx,
    crtblas_layout_t layout,
    crtblas_trans_t transa,
    crtblas_trans_t transb,
    int64_t M, int64_t N, int64_t K,
    crtblas_c128_t alpha,
    const crtblas_c128_t *A, int64_t lda,
    const crtblas_c128_t *B, int64_t ldb,
    crtblas_c128_t beta,
    crtblas_c128_t *C, int64_t ldc,
    crtblas_timing_t *timing_out)
{
    if (!ctx || !A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if ((layout != CRTBLAS_ROW_MAJOR && layout != CRTBLAS_COL_MAJOR) ||
        (transa != CRTBLAS_NO_TRANS && transa != CRTBLAS_TRANS && transa != CRTBLAS_CONJ_TRANS) ||
        (transb != CRTBLAS_NO_TRANS && transb != CRTBLAS_TRANS && transb != CRTBLAS_CONJ_TRANS)) {
        return CRTBLAS_ERR_INVALID_ARG;
    }
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re)  || !std::isfinite(beta.im)) {
        return CRTBLAS_ERR_FALLBACK;
    }

    auto t_start = std::chrono::steady_clock::now();
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));

    bool row_major = (layout == CRTBLAS_ROW_MAJOR);
    bool ta = (transa != CRTBLAS_NO_TRANS);
    bool tb = (transb != CRTBLAS_NO_TRANS);
    bool conj_a = (transa == CRTBLAS_CONJ_TRANS);
    bool conj_b = (transb == CRTBLAS_CONJ_TRANS);

    int64_t a_outer = row_major ? (ta ? K : M) : (ta ? M : K);
    int64_t a_inner = row_major ? (ta ? M : K) : (ta ? K : M);
    int64_t b_outer = row_major ? (tb ? N : K) : (tb ? K : N);
    int64_t b_inner = row_major ? (tb ? K : N) : (tb ? N : K);
    int64_t c_outer = row_major ? M : N;
    int64_t c_inner = row_major ? N : M;

    if (lda < a_inner || ldb < b_inner || ldc < c_inner) {
        return CRTBLAS_ERR_INVALID_ARG;
    }

    // BLAS spec: alpha == (0, 0) must not read A or B (avoids 0 * NaN = NaN)
    if (alpha.re == 0.0 && alpha.im == 0.0) {
        bool b_zero = (beta.re == 0.0 && beta.im == 0.0);
        bool b_one  = (beta.re == 1.0 && beta.im == 0.0);
        if (b_zero) {
            for (int64_t i = 0; i < c_outer; ++i) {
                crtblas_c128_t *row = C + i * ldc;
                for (int64_t j = 0; j < c_inner; ++j) row[j] = {0.0, 0.0};
            }
        } else if (!b_one) {
            for (int64_t i = 0; i < c_outer; ++i) {
                crtblas_c128_t *row = C + i * ldc;
                for (int64_t j = 0; j < c_inner; ++j) {
                    double cr = row[j].re, ci = row[j].im;
                    row[j] = {beta.re * cr - beta.im * ci, beta.re * ci + beta.im * cr};
                }
            }
        }
        if (timing_out) {
            auto t_end = std::chrono::steady_clock::now();
            timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
        return CRTBLAS_OK;
    }

    // STRICT rounds each part of the result once, so it takes each part from one real product with
    // twice the inner dimension instead of adding two rounded products.
    bool strict = (ctx->accuracy == CRTBLAS_ACCURACY_STRICT);
    const int64_t real_K = strict ? 2 * K : K; // inner dimension of the real products
    const bool want_check = ctx->accuracy == CRTBLAS_ACCURACY_ACCURATE && !ctx->has_explicit_spread;
    auto split = [&]() -> crtblas_status_t {
        const bool check = want_check && ctx->fits(std::min<int64_t>(M, 128), std::min<int64_t>(N, 128), K, kNumChecked,
                                                   sizeof(double), 2.0);
        const uint32_t channels = check ? kNumChecked : kNumModuli;
        ctx->split_channels = channels;
        const HostGemm<crtblas_c128_t> g{layout, ta, tb, M, N, K, A, lda, B, ldb, C, ldc,
                                         beta.re == 0.0 && beta.im == 0.0, timing_out};
        const crtblas_status_t rc = split_gemm(
            ctx, g, false,
            [&](int64_t m, int64_t n) { return ctx->fits(m, n, real_K, channels, sizeof(double), 2.0); },
            [&](const crtblas_c128_t *a, const crtblas_c128_t *b, crtblas_c128_t *c, int64_t c_ld, int64_t m, int64_t n,
                crtblas_timing_t *t) {
                return crtblas_zgemm(ctx, layout, transa, transb, m, n, K, alpha, a, lda, b, ldb, beta, c, c_ld, t);
            });
        ctx->split_channels = 0;
        return rc;
    };
    if (ctx->splitting) {
        if (!ctx->check_limits(M, N, real_K, true)) return CRTBLAS_ERR_FALLBACK;
    } else {
        ctx->out_of_memory = false;
        if (!ctx->fits(M, N, real_K, want_check ? kNumChecked : kNumModuli, sizeof(double), 2.0)) return split();
    }

    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uN = static_cast<uint32_t>(N);
    uint32_t uK = static_cast<uint32_t>(real_K);
    int32_t P = choose_scale_bits(uK);

    // Sizes of one real or imaginary plane. In STRICT mode z_Ar and z_Br hold two planes each.
    VkDeviceSize szA = static_cast<VkDeviceSize>(M) * K * sizeof(double);
    VkDeviceSize szB = static_cast<VkDeviceSize>(K) * N * sizeof(double);
    VkDeviceSize szC = static_cast<VkDeviceSize>(M) * N * sizeof(double);
    VkBufferUsageFlags dev_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    // Allocate/reuse the device planes + Ozaki scratch.
    auto alloc_z = [&]() -> bool {
        return ctx->ensure_buf(ctx->z_Ar, strict ? 2 * szA : szA, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
               ctx->ensure_buf(ctx->z_Br, strict ? 2 * szB : szB, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
               (strict ||
                (ctx->ensure_buf(ctx->z_Ai, szA, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                 ctx->ensure_buf(ctx->z_Bi, szB, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) &&
               ctx->ensure_buf(ctx->z_Pr, szC, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
               ctx->ensure_buf(ctx->z_Pi, szC, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
               ctx->allocate_ozaki_scratch(uM, uN, uK, ctx->fp64_channels(uM, uN, uK), false);
    };
    VkDeviceSize up_total = 2 * szA + 2 * szB;
    VkDeviceSize down_total = 2 * szC + 16;
    if (!ctx->alloc_or_reclaim([&] { return alloc_z() && ctx->ensure_staging(up_total, down_total); })) {
        return ctx->splitting ? CRTBLAS_ERR_VULKAN : split();
    }

    auto *up_A = static_cast<double *>(ctx->h_stage_up.mapped);
    auto *up_B = up_A + 2 * M * K;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (!strict) {
        // De-interleave A, B directly into staging buffer (negating imaginary parts if CONJ_TRANS)
        deinterleave_2d_c128(A, a_outer, a_inner, lda, conj_a, up_A, up_A + M * K, a_inner);
        deinterleave_2d_c128(B, b_outer, b_inner, ldb, conj_b, up_B, up_B + K * N, b_inner);

        // Upload all 4 real/imag planes in one command buffer
        vkResetCommandBuffer(ctx->cmd, 0);
        vkBeginCommandBuffer(ctx->cmd, &bi);
        VkBufferCopy cAr{0, 0, szA};
        VkBufferCopy cAi{szA, 0, szA};
        VkBufferCopy cBr{2 * szA, 0, szB};
        VkBufferCopy cBi{2 * szA + szB, 0, szB};
        vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->z_Ar.buffer, 1, &cAr);
        vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->z_Ai.buffer, 1, &cAi);
        vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->z_Br.buffer, 1, &cBr);
        vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->z_Bi.buffer, 1, &cBi);
        vkEndCommandBuffer(ctx->cmd);
        if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;
    }

    // Strides inside contiguous packed planes
    uint32_t a_sr = (row_major != ta) ? uK : 1u;
    uint32_t a_sk = (row_major != ta) ? 1u : static_cast<uint32_t>(M);
    uint32_t b_sr = (row_major != tb) ? 1u : uK;
    uint32_t b_sk = (row_major != tb) ? static_cast<uint32_t>(N) : 1u;
    uint32_t c_sr = row_major ? static_cast<uint32_t>(N) : 1u;
    uint32_t c_sc = row_major ? 1u : static_cast<uint32_t>(M);

    // 4 GPU-resident real Ozaki-II passes:
    //   Pr =  1.0 * Ar * Br + 0.0 * Pr
    //   Pr = -1.0 * Ai * Bi + 1.0 * Pr
    //   Pi =  1.0 * Ar * Bi + 0.0 * Pi
    //   Pi =  1.0 * Ai * Br + 1.0 * Pi
    // or 2 passes of twice the inner dimension in STRICT mode, which reuse the same two input buffers:
    //   Pr = [Ar, -Ai] * [Br; Bi]
    //   Pi = [Ar,  Ai] * [Bi; Br]
    struct Pass { VkBuffer a, b, c; double alpha, beta; };
    const Pass passes[4] = {
        {ctx->z_Ar.buffer, ctx->z_Br.buffer, ctx->z_Pr.buffer,  1.0, 0.0},
        {ctx->z_Ai.buffer, ctx->z_Bi.buffer, ctx->z_Pr.buffer, -1.0, 1.0},
        {ctx->z_Ar.buffer, ctx->z_Bi.buffer, ctx->z_Pi.buffer,  1.0, 0.0},
        {ctx->z_Ai.buffer, ctx->z_Br.buffer, ctx->z_Pi.buffer,  1.0, 1.0},
    };
    const Pass strict_passes[2] = {
        {ctx->z_Ar.buffer, ctx->z_Br.buffer, ctx->z_Pr.buffer, 1.0, 0.0},
        {ctx->z_Ar.buffer, ctx->z_Br.buffer, ctx->z_Pi.buffer, 1.0, 0.0},
    };

    uint32_t eff_spread = ctx->effective_max_spread(P, false);
    uint32_t agg_flags = 0u, agg_spread = 0u;
    for (int p = 0; p < (strict ? 2 : 4); ++p) {
        const Pass &pass = strict ? strict_passes[p] : passes[p];
        ctx->bind_ozaki_buffers(kNumModuli, pass.a, pass.b, pass.c);
        vkResetCommandBuffer(ctx->cmd, 0);
        vkBeginCommandBuffer(ctx->cmd, &bi);
        if (strict) {
            // The second half of the inner dimension follows the first one in each row if the rows of
            // the packed matrix run along it, and in the rows after the first half otherwise.
            bool a_k_inner = (row_major != ta), b_k_inner = (row_major == tb);
            double *a_2nd = up_A + (a_k_inner ? K : M * K);
            double *b_2nd = up_B + (b_k_inner ? K : K * N);
            deinterleave_2d_c128(A, a_outer, a_inner, lda, conj_a != (p == 0), up_A, a_2nd,
                                 a_k_inner ? 2 * K : a_inner);
            deinterleave_2d_c128(B, b_outer, b_inner, ldb, conj_b, p == 0 ? up_B : b_2nd,
                                 p == 0 ? b_2nd : up_B, b_k_inner ? 2 * K : b_inner);
            VkBufferCopy cA{0, 0, 2 * szA};
            VkBufferCopy cB{2 * szA, 0, 2 * szB};
            vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->z_Ar.buffer, 1, &cA);
            vkCmdCopyBuffer(ctx->cmd, ctx->h_stage_up.buffer, ctx->z_Br.buffer, 1, &cB);
            ctx->mem_barrier(ctx->cmd);
        }
        ctx->record_ozaki_compute(ctx->cmd, uM, uN, uK, a_sr, a_sk, b_sr, b_sk, c_sr, c_sc,
                                  pass.alpha, pass.beta, P, true);
        VkBufferCopy rF{0, 2 * szC, 16};
        vkCmdCopyBuffer(ctx->cmd, ctx->d_flags.buffer, ctx->h_stage_down.buffer, 1, &rF);
        vkEndCommandBuffer(ctx->cmd);
        if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;

        uint32_t flags[4] = {};
        ctx->read_flags(static_cast<const uint8_t *>(ctx->h_stage_down.mapped) + 2 * szC, flags);
        agg_flags |= flags[0];
        if (flags[1] > agg_spread) agg_spread = flags[1];
        if (timing_out) {
            crtblas_timing_t pt{};
            ctx->read_timestamps(&pt);
            timing_out->split_ms       += pt.split_ms;
            timing_out->gemm_ms        += pt.gemm_ms;
            timing_out->reconstruct_ms += pt.reconstruct_ms;
            timing_out->total_gpu_ms   += pt.total_gpu_ms;
            timing_out->flags           = agg_flags;
            timing_out->max_spread      = agg_spread;
        }
        if (const crtblas_status_t rc = ctx->verdict(flags[0], eff_spread); rc != CRTBLAS_OK) {
            if (timing_out) {
                auto t_end = std::chrono::steady_clock::now();
                timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            }
            return rc;
        }
    }

    // Download both output planes in one command buffer
    vkResetCommandBuffer(ctx->cmd, 0);
    vkBeginCommandBuffer(ctx->cmd, &bi);
    VkBufferCopy rPr{0, 0, szC};
    VkBufferCopy rPi{0, szC, szC};
    vkCmdCopyBuffer(ctx->cmd, ctx->z_Pr.buffer, ctx->h_stage_down.buffer, 1, &rPr);
    vkCmdCopyBuffer(ctx->cmd, ctx->z_Pi.buffer, ctx->h_stage_down.buffer, 1, &rPi);
    vkEndCommandBuffer(ctx->cmd);
    if (!ctx->submit_and_wait()) return CRTBLAS_ERR_VULKAN;

    const auto *down_ptr = static_cast<const uint8_t *>(ctx->h_stage_down.mapped);
    const auto *pr_buf = reinterpret_cast<const double *>(down_ptr);
    const auto *pi_buf = reinterpret_cast<const double *>(down_ptr + szC);

    bool a_one  = (alpha.re == 1.0 && alpha.im == 0.0);
    bool b_zero = (beta.re  == 0.0 && beta.im  == 0.0);
    bool b_one  = (beta.re  == 1.0 && beta.im  == 0.0); // adds C as it is: 0 * Inf would give NaN

    for (int64_t i = 0; i < c_outer; ++i) {
        const double *pr_row = pr_buf + i * c_inner;
        const double *pi_row = pi_buf + i * c_inner;
        crtblas_c128_t *crow = C + i * ldc;
        if (a_one && b_zero) {
            for (int64_t j = 0; j < c_inner; ++j) {
                crow[j] = {pr_row[j], pi_row[j]};
            }
        } else if (b_zero) {
            for (int64_t j = 0; j < c_inner; ++j) {
                double pr = pr_row[j], pi = pi_row[j];
                crow[j] = {alpha.re * pr - alpha.im * pi, alpha.re * pi + alpha.im * pr};
            }
        } else {
            for (int64_t j = 0; j < c_inner; ++j) {
                double pr = pr_row[j], pi = pi_row[j];
                double cr = crow[j].re, ci = crow[j].im;
                crow[j] = {
                    (alpha.re * pr - alpha.im * pi) + (b_one ? cr : beta.re * cr - beta.im * ci),
                    (alpha.re * pi + alpha.im * pr) + (b_one ? ci : beta.re * ci + beta.im * cr),
                };
            }
        }
    }

    if (timing_out) {
        auto t_end = std::chrono::steady_clock::now();
        timing_out->total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }
    return CRTBLAS_OK;
}

} // extern "C"
