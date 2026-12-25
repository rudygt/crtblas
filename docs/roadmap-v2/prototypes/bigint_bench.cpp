// Exact products of matrices of big integers on a GPU, with the method of the library and as many moduli as needed.
//
//   bigint_bench <part of the device name> <folder with the kernels> <N> <bits> [<file for bigint_check.py>]
//
// N and the number of bits must be multiples of 64, with at most 5760 bits. The numbers are random and have a sign.
// The CPU computes their remainders modulo primes below 8192. The GPU multiplies one matrix for each prime, with the
// kernel madu_64 of gpu_kernels.py. Then the CPU puts the exact results together (Chinese remainder theorem).
// 200 results are compared with ordinary long multiplication.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#define VK(x) \
    do { \
        const VkResult r_ = (x); \
        if (r_ != VK_SUCCESS) { std::printf("%s returned %d\n", #x, int(r_)); std::exit(1); } \
    } while (0)

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties memory;

struct Buffer {
    VkBuffer buffer;
    void *data;
};

// The CPU reads quickly only from memory that it can cache
enum Place { ON_GPU, UPLOAD, DOWNLOAD };

static Buffer make_buffer(VkDeviceSize size, Place place) {
    Buffer b{};
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK(vkCreateBuffer(dev, &bi, nullptr, &b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buffer, &req);
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (place == ON_GPU) want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (place == DOWNLOAD) want |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    while (!(req.memoryTypeBits >> ai.memoryTypeIndex & 1) ||
           (memory.memoryTypes[ai.memoryTypeIndex].propertyFlags & want) != want) {
        if (++ai.memoryTypeIndex == memory.memoryTypeCount) { std::puts("no suitable memory"); std::exit(1); }
    }
    VkDeviceMemory m;
    VK(vkAllocateMemory(dev, &ai, nullptr, &m));
    VK(vkBindBufferMemory(dev, b.buffer, m, 0));
    if (place != ON_GPU) VK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, &b.data));
    return b;
}

static void barrier(VkCommandBuffer cb, VkAccessFlags from, VkAccessFlags to, VkPipelineStageFlags before,
                    VkPipelineStageFlags after) {
    const VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, from, to};
    vkCmdPipelineBarrier(cb, before, after, 0, 1, &b, 0, nullptr, 0, nullptr);
}

using u64 = uint64_t;
using u128 = unsigned __int128;
static const u64 DIGIT = (1 << 30) - 1;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// v mod p for an integer 0 <= v < 2^53
static inline double remainder_of(double v, double p, double inverse) {
    double r = v - std::floor(v * inverse) * p;
    r += r < 0 ? p : 0;
    r -= r >= p ? p : 0;
    return r;
}

static void copy_parallel(void *to, const void *from, size_t bytes) {
    const size_t block = 1 << 20;
#pragma omp parallel for schedule(static)
    for (int64_t at = 0; at < int64_t(bytes); at += block)
        std::memcpy(static_cast<char *>(to) + at, static_cast<const char *>(from) + at,
                    std::min(block, bytes - size_t(at)));
}

int main(int argc, char **argv) {
    if (argc < 5) { std::puts("usage: bigint_bench <device> <kernel folder> <N> <bits> [<file>]"); return 1; }
    const std::string device = argv[1], folder = argv[2];
    const uint32_t N = std::atoi(argv[3]);
    const int bits = std::atoi(argv[4]), limbs = bits / 64;
    if (N == 0 || N % 64 != 0 || bits <= 0 || bits % 64 != 0 || bits > 5760) {
        std::puts("N and bits must be multiples of 64, with at most 5760 bits");
        return 1;
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    VK(vkCreateInstance(&ici, nullptr, &instance));
    uint32_t count = 16;
    VkPhysicalDevice all[16], gpu = nullptr;
    vkEnumeratePhysicalDevices(instance, &count, all);
    VkPhysicalDeviceProperties prop{};
    for (uint32_t i = 0; i < count && !gpu; ++i) {
        vkGetPhysicalDeviceProperties(all[i], &prop);
        if (std::string(prop.deviceName).find(device) != std::string::npos) gpu = all[i];
    }
    if (!gpu) { std::puts("device not found"); return 1; }
    vkGetPhysicalDeviceMemoryProperties(gpu, &memory);

    uint32_t families = 16, family = 0;
    VkQueueFamilyProperties qf[16];
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, qf);
    while (!(qf[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
    const float priority = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.shaderIntegerDotProduct = VK_TRUE;
    VkPhysicalDeviceFeatures features{};
    features.shaderInt16 = VK_TRUE;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.pNext = &f13;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.pEnabledFeatures = &features;
    VK(vkCreateDevice(gpu, &di, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = family;
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 2;
    VkQueryPool timestamps;
    VK(vkCreateQueryPool(dev, &qpi, nullptr, &timestamps));

    VkDescriptorSetLayoutBinding binding[3];
    for (uint32_t i = 0; i < 3; ++i)
        binding[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = 3;
    sli.pBindings = binding;
    VkDescriptorSetLayout set_layout;
    VK(vkCreateDescriptorSetLayout(dev, &sli, nullptr, &set_layout));
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    VkPipelineLayout layout;
    VK(vkCreatePipelineLayout(dev, &pli, nullptr, &layout));
    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &pool_size;
    VkDescriptorPool descriptors;
    VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &descriptors));
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = descriptors;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &set_layout;
    VkDescriptorSet set;
    VK(vkAllocateDescriptorSets(dev, &dai, &set));

    // Primes below 8192, until their product is at least four times the largest possible result
    std::vector<int> prime;
    double product_bits = 0;
    for (int m = 8191; product_bits < 2 * bits + std::log2(N) + 2; m -= 2) {
        bool is_prime = true;
        for (int q = 3; q * q <= m; q += 2) is_prime &= m % q != 0;
        if (is_prime) { prime.push_back(m); product_bits += std::log2(m); }
    }
    const int P = int(prime.size());

    // Number k of row i of A, and number k of column j of B, both with the lowest limb first
    const size_t numbers = size_t(N) * N;
    std::vector<u64> input[2];
    for (int x = 0; x < 2; ++x) {
        input[x].resize(numbers * limbs);
#pragma omp parallel for
        for (int64_t row = 0; row < int64_t(N); ++row) {
            std::mt19937_64 random(1000 * x + row);
            for (size_t l = 0; l < size_t(N) * limbs; ++l) input[x][row * N * limbs + l] = random();
        }
    }
    auto negative = [](int x, size_t e) { return bool((e * 0x9E3779B97F4A7C15ull + x) >> 63); };

    // Remainders: digits of 32 bits times a table of 2^(32 d) mod p. FP64 is exact here, as all sums are below 2^53
    const double start = now();
    const int digits = bits / 32;
    std::vector<double> power(size_t(P) * digits);
    for (int c = 0; c < P; ++c) {
        u64 r = 1;
        for (int d = 0; d < digits; ++d, r = (r << 32) % prime[c]) power[size_t(c) * digits + d] = double(r);
    }
    std::vector<uint16_t> residue[2];
    for (int x = 0; x < 2; ++x) {
        residue[x].resize(numbers * P);
#pragma omp parallel for schedule(static)
        for (int64_t first = 0; first < int64_t(numbers); first += 64) {
            alignas(64) double digit[180][64], sum[64], minus[64];
            for (int e = 0; e < 64; ++e) {
                const u64 *limb = &input[x][(first + e) * limbs];
                for (int d = 0; d < digits; ++d) digit[d][e] = double(uint32_t(limb[d / 2] >> (32 * (d % 2))));
                minus[e] = negative(x, first + e);
            }
            for (int c = 0; c < P; ++c) {
                const double p = prime[c], inverse = 1 / p;
                for (int e = 0; e < 64; ++e) sum[e] = 0;
                for (int d = 0; d < digits; ++d) {
                    const double f = power[size_t(c) * digits + d];
                    for (int e = 0; e < 64; ++e) sum[e] += f * digit[d][e];
                }
                uint16_t *out = &residue[x][size_t(c) * numbers + first];
                for (int e = 0; e < 64; ++e) {
                    double r = remainder_of(sum[e], p, inverse);
                    r = minus[e] != 0 && r != 0 ? p - r : r;
                    out[e] = uint16_t(int(r));
                }
            }
        }
    }
    const double split = now();

    // One product on the GPU for each prime
    const VkDeviceSize in_size = numbers * 2, out_size = numbers * 4;
    const Buffer A = make_buffer(in_size, ON_GPU), B = make_buffer(in_size, ON_GPU), C = make_buffer(out_size, ON_GPU);
    const Buffer up = make_buffer(2 * in_size, UPLOAD), down = make_buffer(out_size, DOWNLOAD);
    const VkBuffer bound[3] = {A.buffer, B.buffer, C.buffer};
    for (uint32_t i = 0; i < 3; ++i) {
        const VkDescriptorBufferInfo info{bound[i], 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = i;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &info;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }
    std::ifstream file(folder + "/madu_64.spv", std::ios::binary);
    const std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
    if (code.empty()) { std::puts("madu_64.spv not found"); return 1; }
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = code.size();
    smi.pCode = reinterpret_cast<const uint32_t *>(code.data());
    VkShaderModule shader;
    VK(vkCreateShaderModule(dev, &smi, nullptr, &shader));
    VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pi.stage.module = shader;
    pi.stage.pName = "main";
    pi.layout = layout;
    VkPipeline pipeline;
    VK(vkCreateComputePipelines(dev, nullptr, 1, &pi, nullptr, &pipeline));

    std::vector<uint16_t> product(numbers * P);
    double gpu_ms = 0;
    const double begin_gpu = now();
    for (int c = 0; c < P; ++c) {
        copy_parallel(up.data, &residue[0][c * numbers], in_size);
        copy_parallel(static_cast<char *>(up.data) + in_size, &residue[1][c * numbers], in_size);
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cb, &begin));
        const VkBufferCopy copy_a{0, 0, in_size}, copy_b{in_size, 0, in_size}, copy_c{0, 0, out_size};
        vkCmdCopyBuffer(cb, up.buffer, A.buffer, 1, &copy_a);
        vkCmdCopyBuffer(cb, up.buffer, B.buffer, 1, &copy_b);
        barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        const uint32_t push[4] = {N, N, N / 2, uint32_t(prime[c])};
        vkCmdResetQueryPool(cb, timestamps, 0, 2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, push);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, timestamps, 0);
        vkCmdDispatch(cb, N / 64, N / 64, 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, timestamps, 1);
        barrier(cb, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT);
        vkCmdCopyBuffer(cb, C.buffer, down.buffer, 1, &copy_c);
        barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT);
        VK(vkEndCommandBuffer(cb));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        VK(vkQueueSubmit(queue, 1, &submit, nullptr));
        VK(vkQueueWaitIdle(queue));
        uint64_t t[2];
        VK(vkGetQueryPoolResults(dev, timestamps, 0, 2, sizeof t, t, 8,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        gpu_ms += double(t[1] - t[0]) * prop.limits.timestampPeriod * 1e-6;
        const int32_t *from = static_cast<const int32_t *>(down.data);
        uint16_t *to = &product[size_t(c) * numbers];
#pragma omp parallel for schedule(static)
        for (int64_t e = 0; e < int64_t(numbers); ++e) to[e] = uint16_t(from[e]);
    }
    const double end_gpu = now();

    // Chinese remainder theorem. With M = product of all primes, the result is the sum of x_p * M / p - turns * M,
    // where x_p = remainder * (M / p)^-1 mod p. M and M / p are stored as digits of 30 bits, so FP64 is exact again
    const int width = int(product_bits / 30) + 2;
    std::vector<u64> modulus(width, 0);
    modulus[0] = 1;
    for (int p : prime) {
        u64 carry = 0;
        for (u64 &d : modulus) { const u64 v = d * p + carry; d = v & DIGIT; carry = v >> 30; }
    }
    std::vector<double> part(size_t(P) * width), inverse_of_part(P);
    for (int c = 0; c < P; ++c) {
        const u64 p = prime[c];
        u64 rest = 0, r = 0;
        for (int w = width - 1; w >= 0; --w) {
            const u64 v = rest << 30 | modulus[w], quotient = v / p;
            rest = v % p;
            part[size_t(c) * width + w] = double(quotient);
            r = (r << 30 | quotient) % p;
        }
        u64 y = 1;
        for (u64 n = p - 2; n; n >>= 1, r = r * r % p) if (n & 1) y = y * r % p;  // r^(p - 2) is the inverse of r
        inverse_of_part[c] = double(y);
    }
    std::vector<int32_t> result(numbers * width);  // digits of 30 bits. The highest one has the sign
#pragma omp parallel for schedule(static)
    for (int64_t first = 0; first < int64_t(numbers); first += 64) {
        alignas(64) double x[64], sum[400][64], turns[64];
        for (int w = 0; w < width; ++w) for (int e = 0; e < 64; ++e) sum[w][e] = 0;
        for (int e = 0; e < 64; ++e) turns[e] = 0;
        for (int c = 0; c < P; ++c) {
            const double p = prime[c], inverse = 1 / p, y = inverse_of_part[c];
            const uint16_t *in = &product[size_t(c) * numbers + first];
            for (int e = 0; e < 64; ++e) {
                x[e] = remainder_of(double(in[e]) * y, p, inverse);
                turns[e] += x[e] * inverse;
            }
            for (int w = 0; w < width; ++w) {
                const double f = part[size_t(c) * width + w];
                for (int e = 0; e < 64; ++e) sum[w][e] += f * x[e];
            }
        }
        for (int e = 0; e < 64; ++e) {
            const int64_t t = int64_t(std::rint(turns[e]));
            int64_t carry = 0;
            for (int w = 0; w < width; ++w) {
                const int64_t v = int64_t(sum[w][e]) - t * int64_t(modulus[w]) + carry;
                result[(first + e) * width + w] = int32_t(w + 1 < width ? v & int64_t(DIGIT) : v);
                carry = v >> 30;
            }
        }
    }
    const double end = now();

    // Long multiplication for 200 of the results
    int wrong = 0;
    std::mt19937 random(7);
    for (int s = 0; s < 200; ++s) {
        const size_t i = random() % N, j = random() % N;
        std::vector<u64> sum(2 * limbs + 2, 0);
        for (size_t k = 0; k < N; ++k) {
            const u64 *x = &input[0][(i * N + k) * limbs], *y = &input[1][(j * N + k) * limbs];
            std::vector<u64> z(2 * limbs + 2, 0);
            for (int a = 0; a < limbs; ++a) {
                u128 v = 0;
                for (int b = 0; b < limbs; ++b) { v += u128(x[a]) * y[b] + z[a + b]; z[a + b] = u64(v); v >>= 64; }
                z[a + limbs] = u64(v);
            }
            const bool minus = negative(0, i * N + k) != negative(1, j * N + k);
            u128 v = minus;
            for (size_t l = 0; l < z.size(); ++l) {
                v += u128(sum[l]) + (minus ? ~z[l] : z[l]);
                sum[l] = u64(v);
                v >>= 64;
            }
        }
        const u64 above = sum.back() >> 63 ? ~u64(0) : 0;
        auto limb = [&](size_t l) { return l < sum.size() ? sum[l] : above; };
        bool same = true;
        for (int w = 0; w < width; ++w) {
            const int l = 30 * w / 64, shift = 30 * w % 64;
            const u64 v = shift ? limb(l) >> shift | limb(l + 1) << (64 - shift) : limb(l);
            const int32_t digit = result[(i * N + j) * width + w];
            same &= digit == int32_t(w + 1 < width ? v & DIGIT : v);
        }
        wrong += !same;
    }
    const double seconds = (split - start) + (end_gpu - begin_gpu) + (end - end_gpu);
    std::printf("%s, N = %u, %d bits, %d primes: %.2f s = %.2f GFLOPS "
                "(remainders %.2f, GPU %.2f with %.2f for the products, results %.2f s), %d of 200 wrong\n",
                prop.deviceName, N, bits, P, seconds, 2e-9 * N * N * N / seconds, split - start,
                end_gpu - begin_gpu, gpu_ms * 1e-3, end - end_gpu, wrong);
    if (argc > 5) {
        FILE *f = std::fopen(argv[5], "w");
        if (!f) { std::puts("cannot write the file"); return 1; }
        for (int x = 0; x < 2; ++x) {
            for (size_t e = 0; e < numbers; ++e) {
                std::fputs(negative(x, e) ? "-0x" : "0x", f);
                for (int l = limbs - 1; l >= 0; --l)
                    std::fprintf(f, "%016llx", (unsigned long long)input[x][e * limbs + l]);
                std::fputc('\n', f);
            }
        }
        for (size_t e = 0; e < numbers; ++e) {
            for (int w = 0; w < width; ++w) std::fprintf(f, "%d ", result[e * width + w]);
            std::fputc('\n', f);
        }
        std::fclose(f);
    }
    return wrong != 0;
}
