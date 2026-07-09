import torch

@torch.no_grad()
def batched_beam_search(model, src, src_mask, max_len, bos_idx=2, eos_idx=3, beam_size=3, length_penalty=1.0):
    device = src.device
    B = src.size(0)
    K = beam_size

    # 编码器全局一次性前向，所有beam共享编码结果
    enc = model.encode(src, src_mask)            # (B, L, D)
    L = enc.size(1)
    D = enc.size(-1)

    # 将编码器输出复制K份，每条句子对应K个beam，合并维度方便并行计算: (B*K, L, D)
    enc = enc.unsqueeze(1).expand(B, K, L, D).reshape(B * K, L, D)
    src_mask = src_mask.unsqueeze(1).expand(B, K, 1, L).reshape(B * K, 1, L)

    # 初始化所有beam序列，全部以BOS起始符开头
    beams = torch.full((B * K, 1), bos_idx, dtype=torch.long, device=device)

    # scores: [B, K] 存储每条句子下K个beam的累计对数概率
    scores = torch.zeros(B, K, device=device)
    scores[:, 1:] = float("-inf")# 初始仅第0条beam有效，其余beam分数设为负无穷，不会被选中

    finished: list[list[tuple[float, list[int]]]] = [[] for _ in range(B)]# finished[b]：存放第b条句子所有已生成EOS的完整译文，元素(归一化分数, token序列)
    active = torch.ones(B, dtype=torch.bool, device=device)# active[b]：标记第b条句子是否还需要继续解码，False代表提前终止

    for step in range(max_len):
        if not active.any():
            break

        tgt_mask = make_std_mask(beams)
        dec = model.decode(enc, src_mask, beams, tgt_mask)   # (B*K, cur_len, D)
        logits = model.generator(dec[:, -1, :])            # (B*K, V)
        logp = torch.log_softmax(logits, dim=-1)
        V = logp.size(-1)

        # 每条beam的原有分数 + 当前所有token对数概率，得到全部候选总分: (B, K, V) -> (B, K*V)
        cand = scores.unsqueeze(-1) + logp.view(B, K, V)
        cand = cand.view(B, K * V)

        # 每条句子取前2K个最高分候选（多取一倍，预留存放EOS完整句子的空间）
        top_scores, top_idx = cand.topk(2 * K, dim=-1)       # (B, 2K)
        top_beam = torch.div(top_idx, V, rounding_mode="trunc")#top_beam = top_idx // V
        top_tok = top_idx % V

        new_beams = torch.zeros(B * K, beams.size(1) + 1, dtype=torch.long, device=device)
        new_scores = torch.full((B, K), float("-inf"), device=device)

        # 张量转到CPU一次性转列表，避免循环内频繁.item()拖慢速度
        top_scores_cpu = top_scores.cpu().tolist()
        top_beam_cpu = top_beam.cpu().tolist()
        top_tok_cpu = top_tok.cpu().tolist()
        active_cpu = active.cpu().tolist()

        # 遍历批次中每一条源句子单独处理
        for b in range(B):
            if not active_cpu[b]:
                new_beams[b * K : (b + 1) * K, :-1] = beams[b * K : (b + 1) * K]
                continue

            n_added = 0
            # 遍历本条句子筛选出的2K个高分候选
            for i in range(2 * K):
                s = top_scores_cpu[b][i]
                beam_i = top_beam_cpu[b][i]
                tok = top_tok_cpu[b][i]

                if tok == eos_idx:# 候选token是EOS：生成完整译文，存入finished完成列表，不加入存活beam
                    seq = beams[b * K + beam_i].tolist() + [eos_idx]
                    lp = ((5.0 + len(seq)) / 6.0) ** length_penalty
                    finished[b].append((s / lp, seq))
                elif n_added < K:# 不是EOS，且存活beam未满K个，加入下一轮迭代
                    new_beams[b * K + n_added, :-1] = beams[b * K + beam_i]
                    new_beams[b * K + n_added, -1] = tok
                    new_scores[b, n_added] = s
                    n_added += 1

            # 提前终止判断：如果已收集≥K条完整译文，且存活beam最优分无法超过最优完整句，则停止解码
            if len(finished[b]) >= K and n_added > 0:
                best_fin = max(f[0] for f in finished[b])
                # 存活序列会继续变长，惩罚只会更大、归一化分数只会更低
                best_alive_norm = new_scores[b, 0].item() / (((5.0 + beams.size(1) + 1) / 6.0) ** length_penalty)
                if best_alive_norm < best_fin:
                    active[b] = False

        beams = new_beams
        scores = new_scores

    # 解码循环结束，把所有未结束的存活beam全部存入完成列表统一筛选
    for b in range(B):
        for i in range(K):
            s = scores[b, i].item()
            if s == float("-inf"):
                continue
            seq = beams[b * K + i].tolist()
            lp = ((5.0 + len(seq)) / 6.0) ** length_penalty
            finished[b].append((s / lp, seq))

    # 每条句子选出归一化分数最高的译文作为最终结果
    results: list[list[int]] = []
    for b in range(B):
        if not finished[b]:
            results.append([bos_idx, eos_idx])
        else:
            finished[b].sort(key=lambda x: x[0], reverse=True)
            results.append(finished[b][0][1])

    return results

def make_std_mask(tgt, pad=0):
    tgt_mask = (tgt != pad).unsqueeze(-2)
    tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(tgt_mask.data)#屏蔽未来词
    return tgt_mask
def subsequent_mask(size):
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)#上三角是1，下三角+对角线是0
    return subsequent_mask == 0#取反
