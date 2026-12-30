# JetOrt 架构

本文是约束，不是介绍。改代码之前先读；改动与本文冲突时，先改本文并说明理由，再改代码。
标有 🔒 的规则由 `tests/architecture_test.rs` 检查，不通过就不能合并。

## 1. 一句话

**引擎收张量、算一次、还张量，不知道模型是做什么的。** 模型怎么喂、结果怎么读，由适配器决定；用户想要什么，由接口层决定。

| 角色 | 回答的问题 | 代码 |
|---|---|---|
| 接口层 | 用户要什么？ | `api/` |
| 适配器 | 这个模型怎么喂、结果怎么读？ | `adapters/` |
| 引擎 | 怎么算得又快又稳？ | `engine/`、`backend/` |

只有接口层是不够的：同样走 `/v1/audio/transcriptions`，有的模型要 fbank，有的要原始波形，blank id 和语言编号也各不相同。这些差别属于模型，不属于用户，也不属于引擎。

## 2. 分层

🔒 从下到上。每个模块只能使用自己和**更低**的层，不能使用同层的其他模块（最底层除外）。

| 层 | 模块 | 职责 | 不许做的事 |
|---|---|---|---|
| 0 | `error` `memory` `task` `tensor` `config` | 公共类型 | 依赖上层 |
| 1 | `model` | 模型在哪、图声明了什么、是什么任务 | 打开 session |
| 1 | `parts` | 可复用零件：分词、fbank、CTC、归一化、音素 | 知道具体模型或请求 |
| 2 | `backend` | ONNX Runtime、TensorRT 缓存与编译、CUDA、CPU | 知道任务 |
| 3 | `engine` | 排队、合批、补齐、形状路由、OOM 恢复 | 知道任务 |
| 4 | `adapters` | 请求 → 张量，张量 → 答案 | 运行模型、开线程、合批 |
| 5 | `serve` | 组合引擎与适配器；模型的加载、淘汰、卸载 | 知道 HTTP 格式 |
| 6 | `api` | OpenAI / KServe / System One 的格式转换 | 处理张量内容（KServe 原始张量除外） |
| 7 | `main` `lib` | 启动 | 业务逻辑 |

另外三条硬规则：

- 🔒 只有 `backend/` 能使用 `ort`。
- 🔒 `engine/` 和 `backend/` 里不能出现任务相关的词（`ModelTask`、`pooling`、`decision_contract` 等）。
- 🔒 单个文件不超过 1000 行。超过通常说明它做了两件事，应按职责拆，而不是按行数切。

## 3. 一次请求怎么走

```
HTTP → api 解析成 TaskInput
     → serve::ModelRegistry::acquire   拿到租约；需要时加载模型
     → Adapter::encode                 TaskInput → Vec<Item>
     → Engine::run                     排队 → 合批 → 选后端 → 前向
         └ Adapter::reduce             每个 item 算完立刻缩小输出（可选）
     → Adapter::decode                 Vec<Outputs> → TaskOutput
     → api 包装成响应
```

`encode` 和 `decode` 在阻塞线程里执行，不占用网络线程。

## 4. 两个核心约定

### `Item`：引擎的工作单位（`src/tensor.rs`）

一个 `Item` 是**批大小为 1** 的一次前向。适配器通过它告诉引擎能不能合批，引擎不猜：

- `with_padded(name, tensor, side)`：第 1 轴是序列轴，可以在 `side` 一侧补零。用它就等于**承诺**：图会用 mask 忽略这一侧的补零，并且每个 item 返回一行。这样的 item 会与其他请求合批。
- `with(name, tensor)`：形状必须原样送进去。只有这种输入的 item 单独运行。

补哪一侧取决于图从哪里读答案：从**最后一个位置**读的图（例如 Qwen3-Reranker）必须用 `Pad::Start`，否则读到的是补零的位置。

承诺错了不会报错，只会让结果悄悄变差，这在 Qwen3-Reranker 上真实发生过。接新模型时，必须把结果和**不经过 jetort、不补零、单条运行**的 ONNX Runtime 结果对数值。拿不准就用 `with`。

### `Adapter`：扩展点（`src/adapters/mod.rs`）

```rust
trait Adapter {
    fn outputs(&self) -> Vec<String>;                                   // 需要哪些输出
    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError>;   // 可以返回多个 item
    fn reduce(&self, item: &Item, outputs: Outputs) -> Result<Outputs, AppError>; // 可选
    fn decode(&self, input: &TaskInput, outputs: Vec<Outputs>) -> Result<TaskOutput, AppError>;
}
```

- 长音频切段、长文本分句都在 `encode` 里做：返回多个 item，在 `decode` 里拼回来。
- 输出很大而最终只要一小部分时（例如逐 token 向量 → 一个句向量），实现 `reduce`，避免整批结果同时占内存。
- 模型自己的编号、缩放、词表从模型目录的文件读取（`config.json` 等），不要写死在代码里。

## 5. 怎么扩展

先从上往下找，**停在第一个够用的**：

1. **现有适配器能表达** → 只加 `config.yaml`，不写代码。
2. **差别只是某个编号、名称或参数** → 让现有适配器从模型文件读取它，或加一个配置字段。
3. **前后处理确实不同** → 在 `adapters/` 加一个实现，在 `adapters::build` 里选用。能复用的算法放 `parts/`。
4. **全新任务** → 再加 `ModelTask`、`TaskInput`、`TaskOutput` 各一项，以及 `api/` 的一个接口。
5. **新的硬件后端** → 只动 `backend/`。

**验收标准：接一个新模型时，`engine/` 和 `backend/` 一行都不用改。** 如果非改不可，先停下来：要么该放进适配器，要么是引擎缺少一个**与任务无关**的能力。后一种情况要能说出至少两类模型会用到它。

任务类型优先由配置里的 `task` 指定。自动识别（`model/describe.rs`）只是方便，新增规则前先问：让用户写一行 `task:` 是不是更简单。

## 6. 不做什么

- **不做 KV cache。** KV cache 是为了逐个生成 token 时不重算前文；一次算完的模型没有“下一步”。带成对 KV 张量的图在加载时拒绝。
- **不在引擎里做循环或多图串联。** 自回归模型要么把循环导出进 ONNX 图（对引擎仍是一次前向），要么不支持。
- **不做动态插件、通用 DAG、依赖注入框架。** 加一个实现、编译进去就够了。
- **不加全局 GPU 排队。** 每个模型的并发已由 session 数限制，GPU 会自己分时；实测加一道全局闸门没有收益。
- **不为单个模型在引擎里开特例。**
- **不做没人用的配置项。**

## 7. 稳定性规则

- **模型状态只在一把锁下改变**（`serve/registry.rs`）。租约计数也在这把锁里增加，所以卸载不会抽走正在使用的模型。
- **session 先来先得**（`backend/pool.rs`）。否则一个需要多次前向的请求会反复抢回 session，其他请求的尾延迟变差。
- **锁不跨 `await`，也不跨前向计算。**
- **查询不产生副作用。** 查询模型信息不会触发加载或淘汰。
- **管理接口只对本机开放。** 加载和卸载接受任意路径，不能暴露给网络，也不能信任转发头。
- **TensorRT 编译在子进程里，一次一个。** 编译内存只有进程退出才能完全归还；编译期间该模型返回可重试的 503，不影响其他模型。
- **内存准入用实测值。** 第一次加载前只有估算，之后用上次实测。
- **先算清楚再淘汰。** 把空闲模型全淘汰也放不下时，一个都不淘汰。启动时按配置顺序占内存，后面的模型不能挤掉前面的。
- **退回到下一个后端必须写日志**，日志和 `/v1/models` 里显示的是实际使用的后端。
- **缓存必须带来源标识**（内容、大小、时间、驱动、精度）。只看“文件存在”会用到旧模型。
- **错误要分清是谁的错**：请求不对是 4xx，模型或设备的问题是 5xx。

## 8. 提交前检查

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked                       # 设置 ORT_DYLIB_PATH 才会运行真实推理测试
```

改了 `backend/`、`engine/`、`adapters/` 或 `parts/` 时，还要在 Jetson 上和改动前的结果比较：

```bash
python3 tools/regress.py compare http://127.0.0.1:11433 tests/golden/orin-agx.json
```

- 答案变化必须能解释。确认是有意的改进后，才用 `record` 更新基线，并在提交说明里写清原因。
- 前处理（fbank、分词、归一化）要和官方实现**对数值**。这类错误不会报错，只会让精度变差。
- 新适配器至少带一个测试，用小输入验证 `encode` 或 `decode`。

检查清单：

- [ ] 没有改 `engine/`、`backend/`，或者能说明为什么这是通用能力
- [ ] 没有新增写死的模型名、编号或路径
- [ ] 没有复制 `parts/` 里已有的算法
- [ ] `with_padded` 的承诺核对过：结果与不补零、单条运行的 ONNX Runtime 一致
- [ ] 被取代的旧代码已删除，没有留两套
