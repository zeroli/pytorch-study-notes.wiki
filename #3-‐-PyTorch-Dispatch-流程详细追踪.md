# PyTorch Dispatch 流程详细追踪

本文档通过追踪 `tensor.add(other)` 操作，详细展示 PyTorch 的 dispatch 机制是如何工作的。

## 示例代码

```python
import torch
x = torch.randn(3, 3, device='cuda', requires_grad=True)
y = torch.randn(3, 3, device='cuda', requires_grad=True)
z = x.add(y)  # 或 z = x + y
```

---

## 完整 Dispatch 调用链

### 阶段 1: Python 入口 → C++ 绑定

#### 1.1 Python 方法调用
- **文件**: Python 用户代码
- **函数**: `x.add(y)`
- **说明**: Python Tensor 的 `add` 方法被调用

#### 1.2 Python 绑定层
- **文件**: `torch/_C/__init__.pyi` (类型声明)
- **实际代码**: 自动生成的绑定代码
- **说明**: Python 调用通过 pybind11 转到 C++

---

### 阶段 2: C++ ATen 层 - 操作声明

#### 2.1 操作注册（编译时）
**文件**: `aten/src/ATen/native/native_functions.yaml:554`

```yaml
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  device_check: NoCheck   # TensorIterator
  structured_delegate: add.out
  variants: function, method
  dispatch:
    SparseCPU, SparseCUDA, SparseMPS, SparseMeta: add_sparse
    SparseCsrCPU, SparseCsrCUDA, SparseCsrMeta: add_sparse_csr
    MkldnnCPU: mkldnn_add
    ZeroTensor: add_zerotensor
    NestedTensorCPU, NestedTensorHPU, NestedTensorCUDA: NestedTensor_add_Tensor
  tags: [core, pointwise]
```

**说明**:
- 定义了 `add` 操作的签名
- 指定了特殊后端的 dispatch 映射（稀疏、MKL-DNN等）
- 对于常规的 CPU/CUDA 稠密张量，会使用默认的结构化 kernel

#### 2.2 自动生成的入口函数
**文件**: `build/aten/src/ATen/ops/add.h` (编译时生成)

```cpp
// 自动生成的函数声明
namespace at {
  inline at::Tensor add(
      const at::Tensor & self,
      const at::Tensor & other,
      const at::Scalar & alpha=1) {
    // 调用 dispatcher
    return at::_ops::add_Tensor::call(self, other, alpha);
  }
}
```

**说明**:
- 由 `torchgen` 工具根据 YAML 自动生成
- 提供用户友好的 API 接口

---

### 阶段 3: Dispatcher - 多级分发核心

#### 3.1 提取 DispatchKeySet
**文件**: `aten/src/ATen/core/dispatch/DispatchKeyExtractor.h:105`

```cpp
template <typename... Args>
DispatchKeySet multi_dispatch_key_set(const Args&... args) {
  return MultiDispatchKeySet().apply(args...).ts;
}
```

**函数**: `MultiDispatchKeySet::operator()`

```cpp
void operator()(const at::Tensor& x) {
  ts = ts | x.key_set();  // 合并所有输入 tensor 的 dispatch key
}
```

**说明**:
- 遍历所有输入参数
- 提取每个 Tensor 的 `DispatchKeySet`
- 使用位运算合并所有 key set
- 对于 CUDA tensor with autograd，keyset 包含: `{AutogradCUDA, CUDA, Dense, ...}`

#### 3.2 Dispatcher 单例查找操作
**文件**: `aten/src/ATen/core/dispatch/Dispatcher.h:115`

```cpp
static Dispatcher& singleton() {
  static Dispatcher& s = realSingleton();
  return s;
}
```

**文件**: `aten/src/ATen/core/dispatch/Dispatcher.cpp:95`

```cpp
C10_EXPORT Dispatcher& Dispatcher::realSingleton() {
  static Dispatcher _singleton;
  return _singleton;
}
```

**说明**:
- 全局单例模式
- 管理所有操作的注册信息

#### 3.3 查找操作的 OperatorHandle
**文件**: `aten/src/ATen/core/dispatch/Dispatcher.cpp:102`

```cpp
std::optional<OperatorHandle> Dispatcher::findOp(const OperatorName& overload_name) {
  return operatorLookupTable_.read([&] (const ska::flat_hash_map<OperatorName, OperatorHandle>& operatorLookupTable) -> std::optional<OperatorHandle> {
    auto found = operatorLookupTable.find(overload_name);
    if (found == operatorLookupTable.end()) {
      return std::nullopt;
    }
    return found->second;
  });
}
```

**说明**:
- 根据操作名称 `"add.Tensor"` 查找对应的 `OperatorHandle`
- 使用哈希表实现快速查找

#### 3.4 OperatorEntry::lookup() - 查找具体 kernel
**文件**: `aten/src/ATen/core/dispatch/OperatorEntry.h:180`

```cpp
const KernelFunction& lookup(DispatchKeySet ks) const {
  const auto idx = ks.getDispatchTableIndexForDispatchKeySet();
  if (C10_UNLIKELY(idx == -1)) {
    reportError(ks.highestPriorityTypeId());
  }
  const auto& kernel = dispatchTable_[idx];
  // 检查 kernel 是否有效
  if (C10_UNLIKELY(!kernel.isValidUnboxed())) {
    if (!kernel.isValid()) {
      reportError(ks.highestPriorityTypeId());
    }
  }
  return kernel;
}
```

**说明**:
- 根据 DispatchKeySet 计算索引
- 从 dispatch table 中获取对应的 kernel 函数
- dispatch table 是一个数组，每个 dispatch key 对应一个槽位

#### 3.5 获取最高优先级的 DispatchKey
**文件**: `c10/core/DispatchKeySet.h` (大约 400-500 行)

```cpp
DispatchKey highestPriorityTypeId() const {
  // 使用位运算找到最高位（最高优先级）
  // 对于 {AutogradCUDA, CUDA, ...}，返回 AutogradCUDA
  return static_cast<DispatchKey>(
    64 - llvm::countLeadingZeros(repr_)
  );
}
```

**说明**:
- 使用前导零计数找到最高位
- Dispatch key 按优先级排序，位位置越高优先级越高
- 顺序: Autograd > Backend > ...

---

### 阶段 4: 第一次 Dispatch - Autograd 层

#### 4.1 Autograd Kernel 执行
**文件**: `torch/csrc/autograd/VariableTypeUtils.h:418`

```cpp
template<typename... Args>
auto dispatch(const c10::OperatorHandle& op,
              c10::DispatchKeySet dispatchKeySet,
              Args&&... args) {
  // Autograd 层处理：记录计算图
  // ...

  // 重新 dispatch 到下一层
  return op.redispatchBoxed(
    dispatchKeySet.remove(DispatchKey::AutogradCUDA),  // 移除 Autograd key
    stack
  );
}
```

**说明**:
- 记录操作到计算图（用于反向传播）
- 保存输入用于梯度计算
- 移除 `AutogradCUDA` key
- 重新 dispatch 到下一个优先级的 key

#### 4.2 Redispatch
**文件**: `aten/src/ATen/core/dispatch/Dispatcher.h:569`

```cpp
void redispatchBoxed(DispatchKeySet ks, Stack* stack) const {
  c10::Dispatcher::singleton().redispatchBoxed(*this, ks, stack);
}
```

**说明**:
- 使用修改后的 DispatchKeySet 重新查找 kernel
- 现在最高优先级是 `CUDA` (Dense)

---

### 阶段 5: 第二次 Dispatch - Backend 层

#### 5.1 结构化 Kernel Meta 函数
**文件**: `aten/src/ATen/native/BinaryOps.cpp:151`

```cpp
TORCH_META_FUNC2(add, Tensor) (
  const Tensor& self, const Tensor& other, const Scalar& alpha
) {
  // 设置输出张量的元信息（shape, dtype, device）
  build_borrowing_binary_op(maybe_get_output(), self, other);
  native::alpha_check(dtype(), alpha);
}
```

**说明**:
- `TORCH_META_FUNC` 是结构化 kernel 的第一阶段
- 计算输出张量的形状和类型
- 不执行实际计算

#### 5.2 结构化 Kernel Impl 函数 (Sub 示例)
**文件**: `aten/src/ATen/native/BinaryOps.cpp:433`

```cpp
TORCH_IMPL_FUNC(sub_out) (
  const Tensor& self, const Tensor& other, const Scalar& alpha, const Tensor& result
) {
  // sub 通过调用 add 实现（alpha 取负）
  add_stub(device_type(), *this, -alpha);
  TORCH_INTERNAL_ASSERT(result.scalar_type() == output().dtype());
}
```

**说明**:
- `TORCH_IMPL_FUNC` 是结构化 kernel 的第二阶段
- 调用 device-specific 的 stub 函数
- `add_stub` 是一个 dispatch stub，根据 device 分发

---

### 阶段 6: Device-Specific Kernel

#### 6.1 Dispatch Stub 声明
**文件**: `aten/src/ATen/native/BinaryOps.h:56`

```cpp
using structured_binary_fn_alpha = void(*)(TensorIteratorBase&, const Scalar& alpha);

DECLARE_DISPATCH(structured_binary_fn_alpha, add_stub);
```

**说明**:
- 声明 `add_stub` dispatch stub
- 这是一个函数指针，会在运行时指向正确的 kernel

#### 6.2 CPU Kernel 实现
**文件**: `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp` (大约 1392 行)

```cpp
// CPU kernel 注册（编译时）
REGISTER_DISPATCH(add_stub, &add_kernel_cpu);

// 实际的 CPU kernel（简化版）
void add_kernel_cpu(TensorIteratorBase& iter, const Scalar& alpha) {
  AT_DISPATCH_ALL_TYPES(iter.dtype(), "add_cpu", [&]() {
    cpu_kernel_vec(
      iter,
      [=](scalar_t a, scalar_t b) -> scalar_t {
        return a + alpha.to<scalar_t>() * b;  // 标量版本
      },
      [=](Vectorized<scalar_t> a, Vectorized<scalar_t> b) {
        return a + alpha.to<scalar_t>() * b;  // 向量化版本
      }
    );
  });
}
```

**说明**:
- 使用 `cpu_kernel_vec` 实现向量化
- 对不同数据类型 dispatch (通过 `AT_DISPATCH_ALL_TYPES`)
- 提供标量和 SIMD 向量化两个版本

#### 6.3 CUDA Kernel 实现
**文件**: `aten/src/ATen/native/cuda/BinaryOpsKernel.cu`

```cpp
// CUDA kernel 注册
REGISTER_DISPATCH(add_stub, &add_kernel_cuda);

// CUDA kernel 实现
void add_kernel_cuda(TensorIteratorBase& iter, const Scalar& alpha) {
  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(kHalf, kBFloat16,
    iter.dtype(), "add_cuda", [&]() {
    gpu_kernel_with_scalars(iter,
      [alpha] GPU_LAMBDA (scalar_t a, scalar_t b) -> scalar_t {
        return a + alpha.to<scalar_t>() * b;
      });
  });
}
```

**说明**:
- 使用 `gpu_kernel_with_scalars` 启动 CUDA kernel
- `GPU_LAMBDA` 宏生成设备代码
- 在 GPU 上并行执行

---

## Dispatch 流程总结图

```
用户代码: x.add(y)
    ↓
Python Binding (pybind11)
    ↓
C++ ATen Entry: at::add(x, y, alpha)
    ↓
[DispatchKeyExtractor] 提取 DispatchKeySet
  - 从 x: {AutogradCUDA, CUDA, Dense}
  - 从 y: {AutogradCUDA, CUDA, Dense}
  - 合并: {AutogradCUDA, CUDA, Dense}
    ↓
[Dispatcher::singleton()] 获取全局 dispatcher
    ↓
[findOp("add.Tensor")] 查找操作
    ↓
[OperatorEntry::lookup(keySet)] 查找 kernel
  - 计算 dispatch table index
  - 获取最高优先级 key: AutogradCUDA
    ↓
═══════════ 第一次 Dispatch ═══════════
    ↓
[AutogradCUDA Kernel] (VariableType)
  - 记录到计算图
  - 保存 input tensors
  - 移除 AutogradCUDA key
  - redispatch(keySet - AutogradCUDA)
    ↓
[OperatorEntry::lookup(keySet)] 再次查找
  - 新的最高优先级: CUDA (Dense)
    ↓
═══════════ 第二次 Dispatch ═══════════
    ↓
[CUDA Kernel] (Native Implementation)
    ↓
[TORCH_META_FUNC] at::meta::add
  - 计算输出 shape/dtype
  - 设置 TensorIterator
    ↓
[TORCH_IMPL_FUNC] (通过 structured delegate)
  - 调用 add_stub(DeviceType::CUDA, ...)
    ↓
[Dispatch Stub] add_stub
  - 函数指针: &add_kernel_cuda
    ↓
═══════════ Device Kernel ═══════════
    ↓
[add_kernel_cuda] CUDA 实现
  - AT_DISPATCH (data type dispatch)
  - gpu_kernel_with_scalars
  - 启动 CUDA kernel
  - 在 GPU 上执行: a + alpha * b
    ↓
返回结果 Tensor
    ↓
返回到 Autograd 层 (包装结果)
    ↓
返回到 Python
```

---

## 关键数据结构

### 1. DispatchKeySet
**文件**: `c10/core/DispatchKeySet.h`

```cpp
class DispatchKeySet {
  uint64_t repr_;  // 64位整数，每位代表一个 dispatch key

  // 合并两个 keyset (位或运算)
  DispatchKeySet operator|(DispatchKeySet other) const;

  // 移除某个 key (位与非运算)
  DispatchKeySet remove(DispatchKey k) const;

  // 获取最高优先级 key (前导零计数)
  DispatchKey highestPriorityTypeId() const;
};
```

### 2. OperatorEntry
**文件**: `aten/src/ATen/core/dispatch/OperatorEntry.h`

```cpp
class OperatorEntry {
  OperatorName name_;                          // 操作名称
  std::optional<AnnotatedSchema> schema_;      // 操作签名

  // Dispatch table: 数组，每个元素对应一个 runtime dispatch key
  std::array<KernelFunction, num_runtime_entries> dispatchTable_;

  DispatchKeyExtractor dispatchKeyExtractor_;  // 提取 dispatch key 的逻辑

  // 查找 kernel
  const KernelFunction& lookup(DispatchKeySet ks) const;
};
```

### 3. KernelFunction
**文件**: `aten/src/ATen/core/boxing/KernelFunction.h`

```cpp
class KernelFunction {
  // Boxed kernel (通用调用接口)
  BoxedKernel boxed_kernel_func_;

  // Unboxed kernel (类型特化的快速路径)
  void* unboxed_kernel_func_;

  // 调用 kernel
  void callBoxed(const OperatorHandle& op,
                 DispatchKeySet ks,
                 Stack* stack) const;

  template<typename Return, typename... Args>
  Return call(const OperatorHandle& op,
              DispatchKeySet ks,
              Args&&... args) const;
};
```

---

## Dispatch Key 优先级

**文件**: `c10/core/DispatchKey.h`

按优先级从高到低：

```cpp
enum class DispatchKey : uint16_t {
  // 最高优先级
  PythonDispatcher,        // Python 重载
  FuncTorchDynamicLayer,   // functorch 动态层

  // 包装器层
  Batched,                 // vmap 批处理
  VmapMode,                // vmap 模式
  FuncTorchGradWrapper,    // functorch grad

  // 功能层
  Functionalize,           // 函数化
  ADInplaceOrView,         // Autograd inplace/view

  // Autograd 层 (per-backend)
  AutogradCPU,             // CPU autograd
  AutogradCUDA,            // CUDA autograd
  AutogradXLA,             // XLA autograd
  // ...

  // Backend 层 (per-backend + per-functionality)
  // Dense backends:
  CPU,                     // CPU dense
  CUDA,                    // CUDA dense
  XLA,                     // XLA dense

  // Sparse backends:
  SparseCPU,               // CPU sparse
  SparseCUDA,              // CUDA sparse

  // Quantized backends:
  QuantizedCPU,            // CPU quantized
  QuantizedCUDA,           // CUDA quantized

  // 最低优先级
  CompositeImplicitAutograd, // Fallback
  CompositeExplicitAutograd, // Fallback
};
```

---

## 实际文件位置汇总

### 核心 Dispatcher 文件
1. **Dispatcher 头文件**: `aten/src/ATen/core/dispatch/Dispatcher.h`
2. **Dispatcher 实现**: `aten/src/ATen/core/dispatch/Dispatcher.cpp`
3. **OperatorEntry**: `aten/src/ATen/core/dispatch/OperatorEntry.h`
4. **DispatchKey**: `c10/core/DispatchKey.h`
5. **DispatchKeySet**: `c10/core/DispatchKeySet.h`
6. **DispatchKeyExtractor**: `aten/src/ATen/core/dispatch/DispatchKeyExtractor.h`
7. **KernelFunction**: `aten/src/ATen/core/boxing/KernelFunction.h`

### 操作注册和实现
8. **操作定义**: `aten/src/ATen/native/native_functions.yaml`
9. **通用实现**: `aten/src/ATen/native/BinaryOps.cpp`
10. **CPU Kernel**: `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`
11. **CUDA Kernel**: `aten/src/ATen/native/cuda/BinaryOpsKernel.cu`
12. **Dispatch Stub 声明**: `aten/src/ATen/native/BinaryOps.h`

### Autograd 层
13. **Variable Type**: `torch/csrc/autograd/VariableTypeUtils.h`
14. **Autograd Functions**: `tools/autograd/templates/Functions.h`

### 文档
15. **Dispatch 机制说明**: `aten/src/ATen/core/dispatch/README.md`
16. **Native Functions 说明**: `aten/src/ATen/native/README.md`
17. **加速器集成**: `docs/source/accelerator/operators.md`

---

## 调试技巧

### 1. 启用 Dispatch Trace
```bash
export TORCH_SHOW_DISPATCH_TRACE=1
python your_script.py
```

输出示例：
```
called op [aten::add.Tensor] with key [AutogradCUDA]
  called op [aten::add.Tensor] with key [CUDA]
```

### 2. 使用 PythonDispatcher
```python
from torch._python_dispatcher import PythonDispatcher

dispatcher = PythonDispatcher()
dispatcher.register(["CPU", "CUDA", "AutogradCPU", "AutogradCUDA"])
print(dispatcher.dispatchTable())
```

### 3. 检查 Dispatch Table
```cpp
// C++ 代码
auto op = c10::Dispatcher::singleton().findSchema({"aten::add", "Tensor"});
std::cout << op->dumpComputedTable() << std::endl;
```

---

## 总结

PyTorch 的 dispatch 机制是一个多层、多级的系统：

1. **多层结构**: Python → C++ Binding → Dispatcher → Autograd → Backend → Device Kernel
2. **动态路由**: 根据输入 tensor 的属性（设备、dtype、layout、requires_grad）动态选择执行路径
3. **优先级系统**: 确保 autograd、tracing、vmap 等功能在实际计算之前执行
4. **可扩展性**: 新的 backend、functionality、wrapper 可以通过注册机制添加
5. **性能优化**:
   - 位运算快速查找
   - Unboxed call 避免装箱开销
   - 向量化 kernel
   - 内联关键路径

这个设计使得 PyTorch 既灵活又高效，能够支持各种设备、数据类型和功能组合。
