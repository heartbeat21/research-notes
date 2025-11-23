# DeepContext: A Context-aware, Cross-platform, and Cross-framework Tool for Performance Profiling and Analysis of Deep Learning Workloads

## motivation

现有工具：

1. System profilers: Linux perf and eBPF 具有查看CPU的能力以及跨框架的支持，但缺少对编程语言的上下文的支持。
2. Hardware profilers: Nsight Systems 缺少框架上下文；rocprof 在上下文感知方面尤其不足。所有这种在跨设备分析都存在限制。
3. Framework profilers: JAX and PyTorch profilers 提供良好的python集成和设备上下文，，但是它们均是专用于某种框架。

因此，现有的工具无法帮助精确定位执行流，难以在复杂系统中帮助解决性能瓶颈。
另外，现有的工具很多都会跟踪记录所有指令，产生庞大的记录文件。并且之后的瓶颈分析变得繁琐(tedious)且依赖人工。
硬件平台和代码框架之间的不匹配也增加分析的难度。没有任何工具能兼容现有的代码框架和硬件平台，这增加了学习难度(increasing learning curves)。

DEEPContext，记录从软件层到硬件层，从python代码到device code on GPUs，实现了跨平台，跨框架。

1. 使用DLMonitor——一个垫片(a shim layer)，将框架代码转为框架无关的形式。
2. 一个自动化的性能分析器，基于性能指标和上下文提供可行的优化建议。
3. 采用了一系列的优化措施加速运行，使其能在真实应用上运行。

## overview

Design aim
: 实现覆盖高层和底层上下文的整体视图
: 支持跨框架的分析
: 支持更快更智能的性能分析

面临的挑战有
: 高层与底层上下文获取方式不同；
: 不同框架实现不同，无法通过插框获取信息；
: 由于复杂的深度学习任务会产生庞大的数据，识别性能问题无法通过人工完成。

DEEPCONTEXT由四个部分组成
: The profiler: 收集硬件GPU和CPU信息，通过GPU和Linux提供的API。
: DLMONITOR: 支持profiler在运行时获取执行上下文。
: performance analyzer
: GUI: 兼容vscode(??!)

## Design and Implementation

### 1. DLMONITOR

> DLMONITOR is a key component of DeepContext, providing a unified interface for obtaining call paths and registering callbacks within deep learning frameworks.
> Profilers interact with deep learning frameworks by invoking DLMONITOR's APIs.

The core APIs

1. dlmonitor_init
2. dlmonitor_callback_register
3. dlmontior_finalize
4. dlmonitor_callPath_get

***Intercepting Framework Operations***: 拦截框架指令

DLMONITOR 拦截PyTorch和JAX的指令，允许profilers使用`dlmontior_callback_register`在每个指令前后注册。

拦截点包括：

- 单个深度学习算子（例如 torch.matmul），
- 计算图编译的开始与结束，
- 张量内存的分配与释放。

在这些拦截点上，profilers可以获取诸如算子输入/输出等信息，并通过 `dlmonitor_callpath_get` 函数获取完整的调用路径。

- PyTorch
  - 使用`aten::addGlobalCallback`拦截算子
- JAX
  - 有两个挑战：JAX不支持算子前后注册回调，JAX会将多个算子编译成一个融合图。
  - 为此，开发了一个二进制插桩工具，在编译算子融合的时候，记录原始算子的调用。

***Intercepting GPU APIs***: 拦截GPU的APIs

具体实现

- NVIDIA GPU，通过CUPTI注册回调
- AMD GPU, 使用RocTracer

此外可以通过增加配置，使用`LD_AUDIT`自定义回调。

***CallPath Intergration***: 调用路径集成

从顶到下形成一条统一的路径(dlmonitor_callpath_get可以允许之选择特定的调用路径)

- python使用CPython 的PyFrame-related 的APIs
- C/C++ 使用libunwind
- 框架调用通过每个CPU进程的影子栈帧(shadow stack)跟踪

//TODO 怎么融合成一条路径？

***Optimizations***: 优化

后向传播不好追踪源代码，所以记录每个前向算子的调用路径和序列号。
在首次调用某个算子的时候，将其 Python 调用路径和框架算子信息存储在**线程局部变量（thread-local variable）**中。

### 2. profilers

***Calling Context Tree***
: 利用调用树更新每个结点的metrics，包括sum, minimum, average, and standard deviation for metrics

***GPU Metrics***
***CPU Metrics***
***Performance Analyzer***

## 笔者总结

本篇论文最大贡献是将多种硬件平台和代码框架以及高级语言结合，以统一的视角看待整个流程。这种特殊的视角可以发现不同阶段（python->pytorch->gpu）。
但缺点很明显，因为没有一部分是自己完成的性能检测，如何整合本身是个巨大的难题，更别提如何扩展，如何跟上框架的改动，这只能是短时的策略。

对我的LLMCOMPASS_COPY大概只有调用生成树可以借鉴。
