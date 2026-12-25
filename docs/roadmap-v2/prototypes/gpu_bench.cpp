// Times one residue channel of a matrix product with the kernels of gpu_kernels.py, and checks the results exactly.
//
//   gpu_bench <part of the device name> <folder with the kernels> <N> <K> ["dp4a mads madu fp32"]
//
// The GFLOPS are for this stage alone: the scaling and the reconstruction are not included.
#include <vulkan/vulkan.h>

#include <algorithm>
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

static Buffer make_buffer(VkDeviceSize size, bool host) {
    Buffer b{};
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK(vkCreateBuffer(dev, &bi, nullptr, &b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buffer, &req);
    const VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    while (!(req.memoryTypeBits >> ai.memoryTypeIndex & 1) ||
           (memory.memoryTypes[ai.memoryTypeIndex].propertyFlags & want) != want) {
        if (++ai.memoryTypeIndex == memory.memoryTypeCount) { std::puts("no suitable memory"); std::exit(1); }
    }
    VkDeviceMemory m;
    VK(vkAllocateMemory(dev, &ai, nullptr, &m));
    VK(vkBindBufferMemory(dev, b.buffer, m, 0));
    if (host) VK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, &b.data));
    return b;
}

int main(int argc, char **argv) {
    if (argc < 5) { std::puts("usage: gpu_bench <device> <kernel folder> <N> <K> [kinds]"); return 1; }
    const std::string device = argv[1], folder = argv[2], kinds = argc > 5 ? argv[5] : "dp4a mads madu fp32";
    const uint32_t N = std::atoi(argv[3]), M = N, K = std::atoi(argv[4]);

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
    std::printf("%s, N = M = %u, K = %u\n", prop.deviceName, N, K);

    // INT8 shapes of VK_KHR_cooperative_matrix. The struct is written out, because old headers don't have it.
    struct Shape { VkStructureType type; void *next; uint32_t M, N, K, a, b, c, result; VkBool32 saturating; uint32_t scope; };
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> extensions(n);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, extensions.data());
    if (std::any_of(extensions.begin(), extensions.end(), [](const VkExtensionProperties &e) {
            return !std::strcmp(e.extensionName, "VK_KHR_cooperative_matrix"); })) {
        const auto shapes = reinterpret_cast<VkResult (*)(VkPhysicalDevice, uint32_t *, Shape *)>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        n = 0;
        shapes(gpu, &n, nullptr);
        std::vector<Shape> v(n, Shape{VkStructureType(1000506001), nullptr, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        shapes(gpu, &n, v.data());
        for (const Shape &s : v) // signed INT8 x signed INT8 -> signed INT32, subgroup scope
            if (s.a == 3 && s.b == 3 && s.c == 5 && s.scope == 3 && !s.saturating)
                std::printf("  matrix unit for INT8: %u x %u, K = %u\n", s.M, s.N, s.K);
    }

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
    for (uint32_t i = 0; i < 3; ++i) binding[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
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

    const VkDeviceSize rows = (N + 383) / 384 * 384; // tiles read rows past the end, and ignore them
    const VkDeviceSize in_size = rows * K * 2, out_size = VkDeviceSize(M) * N * 4;
    const Buffer A = make_buffer(in_size, false), B = make_buffer(in_size, false), C = make_buffer(out_size, false);
    const Buffer host = make_buffer(std::max(2 * in_size, out_size), true);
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
    auto run = [&](auto record) {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cb, &begin));
        record();
        VK(vkEndCommandBuffer(cb));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        VK(vkQueueSubmit(queue, 1, &submit, nullptr));
        VK(vkQueueWaitIdle(queue));
    };

    // Residue channels needed at K = 2048 for FP64 and FP128: see moduli.py
    const struct { const char *name; int m, per_word, fp64, fp128; } kernels[] = {
        {"dp4a", 251, 4, 16, 34}, {"mads", 8191, 2, 10, 20}, {"madu", 8191, 2, 10, 20}, {"fp32", 1021, 2, 13, 26}};
    for (const auto &kd : kernels) {
        if (kinds.find(kd.name) == std::string::npos) continue;
        const bool is_unsigned = !std::strcmp(kd.name, "madu");
        const int half = is_unsigned ? 0 : kd.m / 2;
        std::mt19937 rng(1);
        std::vector<int16_t> a(size_t(M) * K), b(size_t(N) * K);
        for (int16_t &v : a) v = int16_t(int(rng() % kd.m) - half);
        for (int16_t &v : b) v = int16_t(int(rng() % kd.m) - half);
        for (uint32_t k = 0; k < K; ++k) a[k] = b[k] = int16_t(is_unsigned ? kd.m - 1 : -half); // largest possible sum
        std::memset(host.data, 0, 2 * in_size);
        for (int x = 0; x < 2; ++x) {
            const std::vector<int16_t> &src = x ? b : a;
            char *dst = static_cast<char *>(host.data) + x * in_size;
            if (kd.per_word == 2) std::memcpy(dst, src.data(), src.size() * 2);
            else for (size_t i = 0; i < src.size(); ++i) dst[i] = char(src[i]);
        }
        run([&] {
            const VkBufferCopy copy_a{0, 0, in_size}, copy_b{in_size, 0, in_size};
            vkCmdCopyBuffer(cb, host.buffer, A.buffer, 1, &copy_a);
            vkCmdCopyBuffer(cb, host.buffer, B.buffer, 1, &copy_b);
        });
        for (const uint32_t tile : {64u, 96u, 128u}) {
            std::ifstream file(folder + "/" + kd.name + "_" + std::to_string(tile) + ".spv", std::ios::binary);
            const std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
            if (code.empty()) { std::printf("  %s_%u.spv not found\n", kd.name, tile); continue; }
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

            const uint32_t push[4] = {M, N, K / kd.per_word, uint32_t(kd.m)};
            std::vector<double> ms;
            for (double total = 0; ms.size() < 5 || (total < 350 && ms.size() < 200); total += ms.back()) {
                run([&] {
                    vkCmdResetQueryPool(cb, timestamps, 0, 2);
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
                    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, push);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamps, 0);
                    vkCmdDispatch(cb, (N + tile - 1) / tile, (M + tile - 1) / tile, 1);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, timestamps, 1);
                });
                uint64_t t[2];
                VK(vkGetQueryPoolResults(dev, timestamps, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                ms.push_back(double(t[1] - t[0]) * prop.limits.timestampPeriod * 1e-6);
            }
            run([&] {
                const VkBufferCopy copy{0, 0, out_size};
                vkCmdCopyBuffer(cb, C.buffer, host.buffer, 1, &copy);
            });
            size_t wrong = 0, checked = 0;
            const int32_t *result = static_cast<const int32_t *>(host.data);
            for (uint32_t i = 0; i < M; i += i < 4 ? 1 : 61) {
                for (uint32_t j = 0; j < N; j += j < 4 ? 1 : 67, ++checked) {
                    int64_t sum = 0;
                    for (uint32_t k = 0; k < K; ++k) sum += int64_t(a[size_t(i) * K + k]) * b[size_t(j) * K + k];
                    wrong += (sum - result[size_t(i) * N + j]) % kd.m != 0;
                }
            }
            std::sort(ms.begin(), ms.end());
            const double median = ms[ms.size() / 2], tmac = double(M) * N * K / median * 1e-9;
            std::printf("  %s tile %3u: %7.2f ms = %6.2f TMAC/s -> FP64 %5.0f, FP128 %5.0f GFLOPS (%zu of %zu wrong, %zu runs)\n",
                        kd.name, tile, median, tmac, 2e3 * tmac / kd.fp64, 2e3 * tmac / kd.fp128, wrong, checked, ms.size());
            std::fflush(stdout);
            vkDestroyPipeline(dev, pipeline, nullptr);
            vkDestroyShaderModule(dev, shader, nullptr);
        }
    }
}
