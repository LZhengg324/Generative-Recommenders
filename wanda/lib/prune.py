import time 
import heapq 
import torch 
import torch.nn as nn 
from .sparsegpt import SparseGPT 
from .layerwrapper import WrappedGPT
from .data import get_loaders 

from .ablate import AblateGPT 
from generative_recommenders.research.modeling.sequential.hstu import SequentialTransductionUnitJagged

# def find_layers(module, layers=[nn.Linear], name=''):
#     """
#     Recursively find the layers of a certain type in a module.

#     Args:
#         module (nn.Module): PyTorch module.
#         layers (list): List of layer types to find.
#         name (str): Name of the module.

#     Returns:
#         dict: Dictionary of layers of the given type(s) within the module.
#     """
#     res = {}
#     if type(module) in layers:
#         # with open("./found_layers.txt", "a") as f:
#         #     f.write(f"name: {name}, type: {type(module)}, module: {module}\n")
#         res[name] = module
#         # return {name: module}

#     # 检查是否包含目标参数
#     if hasattr(module, "_uvqk"):
#         param = getattr(module, "_uvqk")
#         if isinstance(param, nn.Parameter):
#             res[name + "._uvqk"] = param
#         # return {name: param}

#     for name1, child in module.named_children():
#         res.update(find_layers(
#             child, layers=layers, name=name + '.' + name1 if name != '' else name1
#         ))
#     return res

def find_layers_linear(module, layers=[nn.Linear], name=''):
    """
    Recursively find the layers of a certain type in a module.

    Args:
        module (nn.Module): PyTorch module.
        layers (list): List of layer types to find.
        name (str): Name of the module.

    Returns:
        dict: Dictionary of layers of the given type(s) within the module.
    """
    res = {}
    if type(module) in layers:
        # with open("./found_layers.txt", "a") as f:
        #     f.write(f"name: {name}, type: {type(module)}, module: {module}\n")
        res[name] = module
        # return {name: module}

    # 检查是否包含目标参数
    # if hasattr(module, "_uvqk"):
    #     param = getattr(module, "_uvqk")
    #     if isinstance(param, nn.Parameter):
    #         res[name + "._uvqk"] = param
        # return {name: param}

    for name1, child in module.named_children():
        res.update(find_layers_linear(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res

def find_layers_uvqk(module, layers=[nn.Linear], name=''):
    """
    Recursively find the layers of a certain type in a module.

    Args:
        module (nn.Module): PyTorch module.
        layers (list): List of layer types to find.
        name (str): Name of the module.

    Returns:
        dict: Dictionary of layers of the given type(s) within the module.
    """
    res = {}
    # if type(module) in layers:
    #     # with open("./found_layers.txt", "a") as f:
    #     #     f.write(f"name: {name}, type: {type(module)}, module: {module}\n")
    #     res[name] = module
        # return {name: module}

    # 检查是否包含目标参数
    if hasattr(module, "_uvqk"):
        if isinstance(getattr(module, "_uvqk"), nn.Parameter):
            res[name + "._uvqk"] = module
        # return {name: param}

    for name1, child in module.named_children():
        res.update(find_layers_uvqk(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res

def check_sparsity(model):
    # 检查模型是否有 config 属性
    if hasattr(model, 'config'):
        use_cache = model.config.use_cache 
        model.config.use_cache = False 
    else:
        use_cache = None
    
    # 检查模型结构，适配不同的模型类型
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        # Transformer 类型模型
        layers = model.model.layers
    elif hasattr(model, 'layers'):
        # 直接有 layers 属性
        layers = model.layers
    else:
        # HSTU 模型，可能需要遍历所有模块
        layers = list(model.modules())
    
    count = 0 
    total_params = 0
    
    for i, layer in enumerate(layers):
        # if hasattr(layer, 'weight'):
        #     # 直接有权重的层
        #     W = layer.weight.data
        #     count += (W==0).sum().item()
        #     total_params += W.numel()
        #     print(f"layer {i} ({type(layer).__name__}) sparsity {float((W==0).sum().item())/W.numel():.6f}")
        # else:
        # 尝试找到子层
        linear_subset = find_layers_linear(layer)
        uvqk_subset = find_layers_uvqk(layer)
        sub_count = 0
        sub_params = 0
        for module in linear_subset.values():
            W = module.weight.data
            count += (W==0).sum().item()
            total_params += W.numel()
            sub_count += (W==0).sum().item()
            sub_params += W.numel()
        
        for module in uvqk_subset.values():
            W = getattr(module, "_uvqk").data
            count += (W==0).sum().item()
            total_params += W.numel()
            sub_count += (W==0).sum().item()
            sub_params += W.numel()
        
        if sub_params > 0:
            print(f"layer {i} sparsity {float(sub_count)/sub_params:.6f}")
    
    # 恢复 use_cache 设置
    if use_cache is not None:
        model.config.use_cache = use_cache 
    
    return float(count)/total_params if total_params > 0 else 0.0

def check_sparsity_transformer(model):
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    layers = model.model.layers
    count = 0 
    total_params = 0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        sub_count = 0
        sub_params = 0
        for name in subset:
            W = subset[name].weight.data
            count += (W==0).sum().item()
            total_params += W.numel()

            sub_count += (W==0).sum().item()
            sub_params += W.numel()

        print(f"layer {i} sparsity {float(sub_count)/sub_params:.6f}")

    model.config.use_cache = use_cache 
    return float(count)/total_params 

def prepare_calibration_input(model, dataloader, device):
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    # dev = model.hf_device_map["model.embed_tokens"]
    if "model.embed_tokens" in model.hf_device_map:
        device = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((128, model.seqlen, model.config.hidden_size), dtype=dtype, device=device)
    inps.requires_grad = False
    cache = {'i': 0, 'attention_mask': None, "position_ids": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['position_ids'] = kwargs['position_ids']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(device))
        except ValueError:
            pass 
    layers[0] = layers[0].module

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']
    model.config.use_cache = use_cache

    return inps, outs, attention_mask, position_ids 

def prepare_calibration_input_hstu(model, dataloader, device, nsamples, seq_features_fn, gr_output_length):
    """为HSTU模型准备校准数据，使用Catcher机制"""
    model.eval()
    
    # 找到HSTU模型的第一层（通常是embedding层）
    first_layer = None
    # print(f"model.named_modules(): {list(model.named_modules())}")
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and module.weight is not None:
            # print(f"name: {name}, module: {module}")
            first_layer = module
            break
    
    if first_layer is None:
        raise ValueError("找不到HSTU模型的第一层")
    
    # 创建Catcher类来拦截输入
    class HSTUCatcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.cache = {'i': 0, 'inputs': [], 'outputs': []}
        
        def forward(self, *args, **kwargs):
            # 保存输入数据
            # if len(args) > 0:
            #     self.cache['inputs'].append(args[0].clone())
            # if len(args) > 1:
            #     self.cache['inputs'].append(args[1].clone())
            # if len(args) > 2:
            #     self.cache['inputs'].append(args[2].clone())
            if len(args) >= 4:  # 确保有4个参数
                self.cache['inputs'].append([
                    args[0].clone(),  # past_lengths
                    args[1].clone(),  # past_ids
                    args[2].clone(),  # past_embeddings
                    args[3].clone()   # past_payloads
                ])
            
            # 运行原始模块
            output = self.module(*args, **kwargs)
            
            # 保存输出数据
            self.cache['outputs'].append(output.clone())
            self.cache['i'] += 1
            
            # 如果收集够了样本，抛出异常停止
            if self.cache['i'] >= nsamples:
                raise ValueError("Calibration data collection complete")
            
            return output
    
    # 替换第一层为Catcher
    original_first_layer = first_layer
    catcher = HSTUCatcher(first_layer)
    
    # 替换模型中的第一层
    for name, module in model.named_modules():
        if module is first_layer:
            # 找到父模块和属性名
            parent_name = '.'.join(name.split('.')[:-1])
            attr_name = name.split('.')[-1]
            if parent_name:
                parent_module = model
                for part in parent_name.split('.'):
                    parent_module = getattr(parent_module, part)
                setattr(parent_module, attr_name, catcher)
            else:
                setattr(model, attr_name, catcher)
            break
    
    # 收集校准数据
    sample_count = 0
    for row in dataloader:
        if sample_count >= nsamples:
            break
        
        try:
            # 处理数据
            seq_features, target_ids, target_ratings = seq_features_fn(
                row, device=device, max_output_length=gr_output_length + 1
            )
            
            # 运行模型前向传播
            with torch.no_grad():
                # 计算物品嵌入，就像原代码一样
                input_embeddings = model.module.get_item_embeddings(seq_features.past_ids)
                _ = model(
                    past_lengths=seq_features.past_lengths,
                    past_ids=seq_features.past_ids,
                    past_embeddings=input_embeddings,
                    past_payloads=seq_features.past_payloads
                )
            
        except ValueError as e:
            if "Calibration data collection complete" in str(e):
                break
            else:
                raise e
        
        sample_count += 1
    
    # 恢复原始第一层
    for name, module in model.named_modules():
        if module is catcher:
            parent_name = '.'.join(name.split('.')[:-1])
            attr_name = name.split('.')[-1]
            if parent_name:
                parent_module = model
                for part in parent_name.split('.'):
                    parent_module = getattr(parent_module, part)
                setattr(parent_module, attr_name, original_first_layer)
            else:
                setattr(model, attr_name, original_first_layer)
            break
    
    # 返回收集到的数据
    return catcher.cache['inputs'], catcher.cache['outputs']

def return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before):
    thres_cumsum = sum_before * alpha 
    sort_mask = tmp_metric <= thres_cumsum.reshape((-1,1))
    thres = torch.gather(sort_res[0], dim=1, index=sort_mask.sum(dim=1, keepdims=True)-1)
    W_mask = (W_metric <= thres)
    cur_sparsity = (W_mask==True).sum() / W_mask.numel()
    return W_mask, cur_sparsity

def prune_magnitude(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    layers = model.model.layers 

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        for name in subset:
            W = subset[name].weight.data 
            W_metric = torch.abs(W)
            if prune_n != 0:
                W_mask = (torch.zeros_like(W)==1)
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel()*args.sparsity_ratio)].cpu()
                W_mask = (W_metric<=thresh)

            W[W_mask] = 0

def prune_wanda(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    use_cache = model.config.use_cache 
    model.config.use_cache = False 

    print("loading calibdation data")
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=model.seqlen,tokenizer=tokenizer)
    print("dataset loading complete")
    with torch.no_grad():
        inps, outs, attention_mask, position_ids = prepare_calibration_input(model, dataloader, device)

    layers = model.model.layers
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        if f"model.layers.{i}" in model.hf_device_map:   ## handle the case for llama-30B and llama-65B, when the device map has multiple GPUs;
            dev = model.hf_device_map[f"model.layers.{i}"]
            inps, outs, attention_mask, position_ids = inps.to(dev), outs.to(dev), attention_mask.to(dev), position_ids.to(dev)

        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        for h in handles:
            h.remove()

        for name in subset:
            print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
            if prune_n != 0:
                # structured n:m sparsity
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                sort_res = torch.sort(W_metric, dim=-1, stable=True)

                if args.use_variant:
                    # wanda variant 
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    sum_before = W_metric.sum(dim=1)

                    alpha = 0.4
                    alpha_hist = [0., 0.8]
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    while (torch.abs(cur_sparsity - args.sparsity_ratio)>0.001) and (alpha_hist[1]-alpha_hist[0]>=0.001):
                        if cur_sparsity > args.sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha

                        alpha = alpha_new 
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")
                else:
                    # unstructured pruning
                    indices = sort_res[1][:,:int(W_metric.shape[1]*args.sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)

            subset[name].weight.data[W_mask] = 0  ## set weights to zero 

        for j in range(args.nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        inps, outs = outs, inps

    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()

def prune_wanda_hstu(args, model, dataloader, device, seq_features_fn, gr_output_length, prune_n=0, prune_m=0):
    """Pruning HSTU model with Wanda"""
    overall_sparsity = check_sparsity(model.module)
    print(f"Overall sparsity: {overall_sparsity:.4f}")
    
    print("Start Pruning HSTU model with Wanda...")
    
    # find all linear layers
    # layers_to_prune = find_layers(model.module, layers=[nn.Linear])

    linear_layer_to_prune = find_layers_linear(model.module)
    uvqk_layer_to_prune = find_layers_uvqk(model.module)

    # with open("./found_layers.txt", "a") as f:
    #     for name, module in uvqk_layer_to_prune.items():
    #         f.write(f"name: {name}, type: {type(module)}, module: {module}\n")

    print(f"found {len(linear_layer_to_prune) + len(uvqk_layer_to_prune)} layers to prune")
    # print(f"found {len(linear_layer_to_prune)} layers to prune")
    
    # calibration data 
    print("loading calibdation data")
    calibration_inputs, _ = prepare_calibration_input_hstu(
        model, dataloader, device, args.nsamples, seq_features_fn, gr_output_length
    )
    print("dataset loading complete")
    
    # Wrap linear layers
    wrapped_layers = {}
    for name, layer in linear_layer_to_prune.items():
        wrapped_layers[name] = WrappedGPT(layer)
    
    # Define hook function
    def add_batch(name):
        def tmp(_, inp, out):
            wrapped_layers[name].add_batch(inp[0].data, out.data)
        return tmp
    
    # Register all hooks
    handles = []
    for name in linear_layer_to_prune:
        handles.append(linear_layer_to_prune[name].register_forward_hook(add_batch(name)))
    
    # Use calibration data to run model and collect activation statistics
    print("Collect activation statistics...")
    for calib_input in calibration_inputs:
        with torch.no_grad():
            # Calculate item embeddings, like the original code
            # input_embeddings = model.module.get_item_embeddings(calib_input[1])  # calib_input[1] = past_ids
            _ = model(
                past_lengths=calib_input[0],
                past_ids=calib_input[1],
                past_embeddings=calib_input[2],
                # past_embeddings=input_embeddings,
                past_payloads=calib_input[3]
            )
    
    # Remove hooks
    for handle in handles:
        handle.remove()
    
    # Pruning linear layers
    print("Start pruning linear layers...")
    with torch.no_grad():
        for layer_name, layer in linear_layer_to_prune.items():
            print(f"Pruning layer: {layer_name}")
            
            # Calculate WANDA metric: |W| * sqrt(activation_norm)
            W_metric = torch.abs(layer.weight.data) * torch.sqrt(wrapped_layers[layer_name].scaler_row.reshape((1, -1)))
            
            # Create pruning mask
            W_mask = (torch.zeros_like(W_metric) == 1)
            
            if prune_n != 0:
                # Semi-structured pruning n:m
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii:(ii+prune_m)].float()
                        W_mask.scatter_(1, ii+torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
            else:
                # Unstructured pruning
                sort_res = torch.sort(W_metric, dim=-1, stable=True)
                
                if args.use_variant:
                    # WANDA variant - use binary search
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    sum_before = W_metric.sum(dim=1)
                    
                    alpha = 0.4
                    alpha_hist = [0., 0.8]
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    
                    # Binary search to find appropriate alpha
                    while (torch.abs(cur_sparsity - args.sparsity_ratio) > 0.001) and (alpha_hist[1] - alpha_hist[0] >= 0.001):
                        if cur_sparsity > args.sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha
                        
                        alpha = alpha_new
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    
                    print(f"layer {layer_name}: alpha={alpha:.4f}, sparsity={cur_sparsity:.6f}")
                else:
                    # Standard WANDA: prune directly by ratio
                    indices = sort_res[1][:, :int(W_metric.shape[1] * args.sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)
            
            # Apply pruning mask
            layer.weight.data[W_mask] = 0
            
            # Calculate actual sparsity
            actual_sparsity = (layer.weight.data == 0).float().mean().item()
            print(f"Linear layer: {layer_name} prune complete, sparsity: {actual_sparsity:.4f}")

        print("Start pruning UVQK layers...")
    # with torch.no_grad():
        # for name, mod in uvqk_layer_to_prune.items():
        #     print(f"Pruning layer: {name}")
        #     uvqk = mod._uvqk  # Parameter
        #     H, L, A = mod._num_heads, mod._linear_dim, mod._attention_dim

        #     # 切视图（view），直接改会写回 uvqk 的 storage
        #     i0 = 0
        #     i1 = i0 + L * H
        #     i2 = i1 + L * H
        #     i3 = i2 + A * H
        #     i4 = i3 + A * H

        #     U = uvqk[:, i0:i1]
        #     V = uvqk[:, i1:i2]
        #     Q = uvqk[:, i2:i3]
        #     K = uvqk[:, i3:i4]

        #     for W in (U, V, Q, K):
        #         W_metric = W.abs()
        #         if prune_n != 0:
        #             W_mask = torch.zeros_like(W, dtype=torch.bool)
        #             for ii in range(0, W_metric.shape[1], prune_m):
        #                 tmp = W_metric[:, ii:ii+prune_m].float()
        #                 idx = torch.topk(tmp, prune_n, dim=1, largest=False).indices
        #                 W_mask.scatter_(1, ii + idx, True)
        #         else:
        #             k = int(W.numel() * args.sparsity_ratio)
        #             thresh = torch.kthvalue(W_metric.flatten(), k).values
        #             W_mask = (W_metric <= thresh)

        #         W[W_mask] = 0

        #     # 关键：重建 Parameter（触发预打包/图更新），并保证连续
        #     new_uvqk = uvqk.detach().clone().contiguous()
        #     mod._uvqk = torch.nn.Parameter(new_uvqk, requires_grad=False)

        #     if hasattr(mod, "repack"):  # 如果你的模块有预打包接口
        #         mod.repack()

        #     sparsity = (mod._uvqk == 0).float().mean().item()
        #     print(f"UVQK layer: {name} prune complete, sparsity: {sparsity:.4f}")
        
        def split_uvqk(module):
            uvqk = getattr(module, "_uvqk").data
            print(f"Before\nuvqk shape: {uvqk.shape}\nuvqk: {uvqk}")
            H = module._num_heads
            L = module._linear_dim
            A = module._attention_dim

            # column intervals
            i0 = 0
            i1 = i0 + L * H         # U
            i2 = i1 + L * H         # V
            i3 = i2 + A * H         # Q
            i4 = i3 + A * H         # K

            U = uvqk[:, i0:i1]         # [embedding_dim, L*H]
            V = uvqk[:, i1:i2]         # [embedding_dim, L*H]
            Q = uvqk[:, i2:i3]         # [embedding_dim, A*H]
            K = uvqk[:, i3:i4]         # [embedding_dim, A*H]

            return U, V, Q, K
        
        def recombine_uvqk(module, U, V, Q, K):
            """重新组合UVQK参数"""
            uvqk = getattr(module, "_uvqk").data
            H = module._num_heads
            L = module._linear_dim
            A = module._attention_dim

            i0 = 0
            i1 = i0 + L * H
            i2 = i1 + L * H
            i3 = i2 + A * H
            i4 = i3 + A * H

            uvqk[:, i0:i1] = U
            uvqk[:, i1:i2] = V
            uvqk[:, i2:i3] = Q
            uvqk[:, i3:i4] = K

            print(f"After\nuvqk shape: {uvqk.shape}\nuvqk: {uvqk}")

        # Pruning UVQK layers
        print("Start pruning UVQK layers...")
        for name, module in uvqk_layer_to_prune.items():
            print(f"Pruning layer: {name}")
            
            # Calculate W metric magnitude: |W| 
            U, V, Q, K = split_uvqk(module)
            for W in [U, V, Q, K]:
                W_metric = torch.abs(W)
                if prune_n != 0:
                    W_mask = (torch.zeros_like(W)==1)
                    for ii in range(W_metric.shape[1]):
                        if ii % prune_m == 0:
                            tmp = W_metric[:,ii:(ii+prune_m)].float()
                            W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
                else:
                    thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel()*args.sparsity_ratio)].cpu()
                    W_mask = (W_metric<=thresh)

                W[W_mask] = 0

            recombine_uvqk(module, U, V, Q, K)
            actual_sparsity = (getattr(module, "_uvqk") == 0).float().mean().item()
            print(f"UVQK layer: {name} prune complete, sparsity: {actual_sparsity:.4f}")
    
    # Calculate overall sparsity
    overall_sparsity = check_sparsity(model.module)
    print(f"Overall sparsity: {overall_sparsity:.4f}")
    
    print("HSTU model Wanda pruning complete!")
    torch.cuda.empty_cache()

@torch.no_grad()
def prune_sparsegpt(args, model, tokenizer, dev, prune_n=0, prune_m=0):
    ## SparseGPT code available at: https://github.com/IST-DASLab/sparsegpt/tree/f5c25005a61f96a0933ca2f95705a963585aafaa
    print('Starting ...')
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=model.seqlen,tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    if "model.embed_tokens" in model.hf_device_map:
        dev = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None, "position_ids": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['position_ids'] = kwargs['position_ids']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i]
        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            print(f"layer {i} device {dev}")
            inps, outs, attention_mask, position_ids = inps.to(dev), outs.to(dev), attention_mask.to(dev), position_ids.to(dev)

        subset = find_layers(layer)

        gpts = {}
        for name in subset:
            gpts[name] = SparseGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            print('Pruning ...')

            gpts[name].fasterprune(args.sparsity_ratio, prune_n=prune_n, prune_m=prune_m, percdamp=0.01, blocksize=128)
            gpts[name].free()

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        layers[i] = layer 
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()



@torch.no_grad()
def prune_ablate(args, model, tokenizer, dev, prune_n=0, prune_m=0):
    ## SparseGPT code available at: https://github.com/IST-DASLab/sparsegpt/tree/f5c25005a61f96a0933ca2f95705a963585aafaa
    print('Starting ...')
    dataloader, _ = get_loaders("c4",nsamples=args.nsamples,seed=args.seed,seqlen=model.seqlen,tokenizer=tokenizer)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    if "model.embed_tokens" in model.hf_device_map:
        dev = model.hf_device_map["model.embed_tokens"]

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None, "position_ids": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['position_ids'] = kwargs['position_ids']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i]
        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            print(f"layer {i} device {dev}")
            inps, outs, attention_mask, position_ids = inps.to(dev), outs.to(dev), attention_mask.to(dev), position_ids.to(dev)

        subset = find_layers(layer)

        gpts = {}
        for name in subset:
            gpts[name] = AblateGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            print('Pruning ...')

            if args.prune_method == "ablate_wanda_seq":
                prune_mask = gpts[name].get_wanda_mask(args.sparsity_ratio, prune_n, prune_m)
            elif args.prune_method == "ablate_mag_seq":
                prune_mask = gpts[name].get_mag_mask(args.sparsity_ratio, prune_n, prune_m)
            elif "iter" in args.prune_method:
                prune_mask = None 

            gpts[name].fasterprune(args, args.sparsity_ratio, mask=prune_mask, prune_n=prune_n, prune_m=prune_m, percdamp=0.01, blocksize=128)
            gpts[name].free()

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        layers[i] = layer 
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()