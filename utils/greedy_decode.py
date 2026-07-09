import torch
from utils.data_loader2 import subsequent_mask
from torch.autograd import Variable

def greedy_decode(model, src, src_mask, max_len, start_symbol, pad_idx=0, eos_idx=3):
    batch_size = src.size(0)
    model = model.module if isinstance(model, torch.nn.DataParallel) else model
    memory = model.encode(src, src_mask)  # (batch_size, src_seq_len, d_model)
    ys = torch.full((batch_size, 1), start_symbol, dtype=torch.long, device=src.device)#样本初始化为起始符 BOS
    finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device) #(batch_size,)解束符EOS

    for i in range(max_len - 1):
        #tgt_mask = subsequent_mask(ys.size(1)).type_as(src.data)  # (1, tgt_len, tgt_len)
        out = model.decode(memory, src_mask, Variable(ys), Variable(subsequent_mask(ys.size(1)).type_as(src.data)))
        #(ys, memory, src_mask, tgt_mask)  # (batch_size, tgt_len, d_model)
        log_probs = model.generator(out[:, -1])  # (batch_size, vocab_size)

        _, next_word = torch.max(log_probs, dim=1)     # (batch_size,)
        next_word = next_word.masked_fill(finished, pad_idx)
        finished = finished | (next_word == eos_idx)
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)
        if finished.all():
            break
    return ys
