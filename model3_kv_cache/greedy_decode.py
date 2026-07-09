import torch

def greedy_decode(model, src, src_mask, max_len, start_symbol, pad_idx=0, eos_idx=3):
    batch_size = src.size(0)
    model = model.module if isinstance(model, torch.nn.DataParallel) else model
    memory = model.encode(src, src_mask)  # (batch_size, src_seq_len, d_model)
    ys = torch.full((batch_size, 1), start_symbol, dtype=torch.long, device=src.device)#样本初始化为起始符 BOS
    finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device) #(batch_size,)解束符EOS
    past_key_value=tuple(((None, None),(None, None)) for _ in range(6))
    for i in range(max_len - 1):
        current_tgt = ys[:, -1:]
        tgt_mask = None
        out, past_key_value = model.decode(memory, src_mask, current_tgt, tgt_mask, step=i, use_kv_cache=True, past_key_value=past_key_value)
        log_probs = model.generator(out[:, -1])  # (batch_size, vocab_size)

        _, next_word = torch.max(log_probs, dim=1)     # (batch_size,)
        next_word = next_word.masked_fill(finished, pad_idx)
        finished = finished | (next_word == eos_idx)
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)
        if finished.all():
            break
    return ys