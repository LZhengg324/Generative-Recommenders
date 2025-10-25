# WANDA 剪枝模型推理速度比较实验

本目录包含了用于比较WANDA剪枝前后模型推理速度的完整实验工具。

## 文件说明

### 主要脚本
- `wanda_speed_test.py`: 主要的推理速度比较脚本
- `test_single_model.py`: 单模型推理速度测试脚本
- `inference_benchmark.py`: 完整的推理基准测试脚本（功能更全面）

### 运行脚本
- `run_speed_test.sh`: Linux/Mac 批处理脚本
- `run_speed_test.bat`: Windows 批处理脚本

## 使用方法

### 1. 准备模型

首先需要准备两个模型：
- **原始模型**: 未剪枝的原始模型
- **剪枝模型**: 使用WANDA剪枝后的模型

#### 生成剪枝模型
```bash
# 运行WANDA剪枝
python main.py \
    --model meta-llama/Llama-2-7b-hf \
    --prune_method wanda \
    --sparsity_ratio 0.5 \
    --sparsity_type unstructured \
    --save_model ./pruned_model \
    --save ./results
```

### 2. 运行推理速度比较

#### 方法1: 使用批处理脚本（推荐）
```bash
# Linux/Mac
bash run_speed_test.sh

# Windows
run_speed_test.bat
```

#### 方法2: 直接运行Python脚本
```bash
python wanda_speed_test.py \
    --original_model meta-llama/Llama-2-7b-hf \
    --pruned_model ./pruned_model \
    --device cuda:0
```

#### 方法3: 测试单个模型
```bash
# 测试原始模型
python test_single_model.py --model_path meta-llama/Llama-2-7b-hf

# 测试剪枝模型
python test_single_model.py --model_path ./pruned_model
```

### 3. 参数说明

#### wanda_speed_test.py 参数
- `--original_model`: 原始模型路径
- `--pruned_model`: 剪枝模型路径
- `--device`: 设备（默认: cuda:0）

#### test_single_model.py 参数
- `--model_path`: 模型路径
- `--device`: 设备（默认: cuda:0）
- `--num_runs`: 测试轮数（默认: 3）

## 输出结果

### 1. 控制台输出
```
==========================================
WANDA 剪枝模型推理速度比较
==========================================

1. 测试原始模型
----------------------------------------
加载模型: meta-llama/Llama-2-7b-hf
模型加载完成
开始推理速度测试，共 10 个样本，3 轮测试
第 1/3 轮测试...
  样本 1: 0.245s, 204.1 tokens/s
  样本 2: 0.238s, 210.1 tokens/s
  ...

2. 测试剪枝模型
----------------------------------------
...

3. 性能比较结果
==========================================
指标                     原始模型        剪枝模型        提升
--------------------------------------------------------------------------------
平均推理时间(s)          0.241           0.198           +17.8%
平均吞吐量(tokens/s)     207.5           252.5           +21.7%
最快推理时间(s)          0.198           0.165           +16.7%
最高吞吐量(tokens/s)     252.5           303.0           +20.0%
```

### 2. JSON结果文件
- `wanda_inference_comparison.json`: 详细的比较结果
- `model_speed_test_*.json`: 单模型测试结果

## 实验设计说明

### 1. 测试样本
使用10个不同的提示词，涵盖不同主题：
- AI和机器学习
- 技术和科学
- 社会和环境
- 教育和意识

### 2. 测试方法
- **预热**: 运行2轮预热测试
- **正式测试**: 运行3-5轮正式测试
- **统计**: 计算平均值、标准差、最值

### 3. 性能指标
- **推理时间**: 生成50个新token的时间
- **吞吐量**: tokens per second
- **稳定性**: 时间标准差

### 4. 环境控制
- 使用相同的设备
- 相同的生成参数
- 相同的测试样本
- 清理GPU缓存

## 预期结果

### 1. 稀疏性剪枝的优势
- **推理加速**: 通常有10-30%的速度提升
- **内存效率**: 减少内存使用
- **计算优化**: 跳过0值计算

### 2. 影响因素
- **稀疏度**: 更高的稀疏度通常带来更大的加速
- **硬件支持**: 现代GPU对稀疏计算有更好的支持
- **模型大小**: 大模型通常有更明显的加速效果

## 故障排除

### 1. 常见问题
- **CUDA内存不足**: 减少batch size或使用CPU
- **模型加载失败**: 检查模型路径和权限
- **结果异常**: 检查设备一致性和环境

### 2. 调试建议
- 使用 `test_single_model.py` 单独测试每个模型
- 检查GPU内存使用情况
- 验证模型是否正确加载

## 扩展功能

### 1. 自定义测试
可以修改 `test_prompts` 列表来测试特定的提示词。

### 2. 批量测试
可以修改批处理脚本来测试多个不同的剪枝配置。

### 3. 详细分析
使用 `inference_benchmark.py` 获得更详细的性能分析。

## 注意事项

1. **设备一致性**: 确保两个模型在相同设备上测试
2. **环境稳定**: 避免在测试过程中运行其他GPU密集型任务
3. **结果解释**: 稀疏性剪枝的加速效果取决于硬件和软件支持
4. **多次测试**: 建议多次运行以获得稳定的结果


