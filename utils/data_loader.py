import os
import json
import torch
from torch.utils.data import Dataset
import sentencepiece as spm
from torch.nn.functional import pad

def tokenizer_load(path, language):
    sp = spm.SentencePieceProcessor()
    if language in ["中文", "chinese", "ch"]:
        sp.Load(os.path.join(path, "chn.model"))
    elif language in ["英文", "english", "en"]:
        sp.Load(os.path.join(path, "eng.model"))
    else:
        raise ValueError(f"不支持的语言类型: {language}")
    return sp

def collate_batch(batch, src_tokenizer, tgt_tokenizer, device, max_limit=None, pad_id=0, bos_idx=2, eos_idx=3):
    bos_id = torch.tensor([bos_idx], device=device)
    eos_id = torch.tensor([eos_idx], device=device)
    src_list, tgt_list, tgt_text_list = [], [], []
    
    max_src_len = 0
    max_tgt_len = 0
    
    for (_src, _tgt) in batch:
        tgt_text_list.append(_tgt)
        src_ids = torch.tensor(src_tokenizer.EncodeAsIds(_src), dtype=torch.int64, device=device)
        tgt_ids = torch.tensor(tgt_tokenizer.EncodeAsIds(_tgt), dtype=torch.int64, device=device)
        processed_src = torch.cat([bos_id, src_ids, eos_id], 0)
        processed_tgt = torch.cat([bos_id, tgt_ids, eos_id], 0)
        max_src_len = max(max_src_len, len(processed_src))
        max_tgt_len = max(max_tgt_len, len(processed_tgt))
        
        src_list.append(processed_src)
        tgt_list.append(processed_tgt)

    if max_limit is not None:
        max_src_len = min(max_src_len, max_limit)
        max_tgt_len = min(max_tgt_len, max_limit)
        
    padded_src_list = []
    padded_tgt_list = []
    for src, tgt in zip(src_list, tgt_list):
        # 安全截断：如果长度超过 max_limit，截断尾部并强制补上 eos_idx，保证句子完整性
        if max_limit is not None and len(src) > max_limit:
            src = torch.cat([src[:max_limit-1], eos_id], dim=0)
        if max_limit is not None and len(tgt) > max_limit:
            tgt = torch.cat([tgt[:max_limit-1], eos_id], dim=0)
            
        # 动态 Padding 到当前 Batch 的 max_len
        padded_src = pad(src, (0, max_src_len - len(src)), value=pad_id)
        padded_tgt = pad(tgt, (0, max_tgt_len - len(tgt)), value=pad_id)
        
        padded_src_list.append(padded_src)
        padded_tgt_list.append(padded_tgt)
        
    src = torch.stack(padded_src_list)
    tgt = torch.stack(padded_tgt_list)
    
    return Batch(src, tgt, pad=pad_id, tgt_text=tgt_text_list)

class Batch:
    def __init__(self, src, tgt=None, pad=0, tgt_text=None):
        self.src = src
        self.src_mask = (src != pad).unsqueeze(-2)#屏蔽 padding
        self.tgt_text = tgt_text
        if tgt is not None:
            self.tgt = tgt[:, :-1]#最后一位没有对应的下一个词
            self.tgt_y = tgt[:, 1:]#第一位没有前序词来预测
            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            self.ntokens = (self.tgt_y != pad).data.sum()#统计非padding的token

    @staticmethod
    def make_std_mask(tgt, pad):
        tgt_mask = (tgt != pad).unsqueeze(-2)
        tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(tgt_mask.data)#屏蔽未来词
        return tgt_mask
    
def subsequent_mask(size):
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)#上三角是1，下三角+对角线是0
    return subsequent_mask == 0#取反

class MTDataset(Dataset):
    def __init__(self, data_path, tokenizer_dir, device, max_limit=60, padding_idx=0, bos_idx=2, eos_idx=3):
        super().__init__()
        self.data = self.load_data(data_path)
        self.sp_en = tokenizer_load(tokenizer_dir,'en')
        self.sp_ch = tokenizer_load(tokenizer_dir,'ch')
        self.device = device
        self.max_limit = max_limit
        self.pad_idx = padding_idx 
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        src_text = item[0]
        tgt_text = item[1]
        return src_text, tgt_text

    def load_data(self, data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data

    def collate_fn(self, batch):
        return collate_batch(batch, self.sp_en, self.sp_ch, self.device, self.max_limit, self.pad_idx, self.bos_idx, self.eos_idx)
