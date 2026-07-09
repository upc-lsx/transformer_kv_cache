import json
path = "/home/priip06_1/lsx/transformer_pytorch/data/dataset/test.json"#dev.json"#test.json" #
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
# print(json.dumps(data[:3], ensure_ascii=False, indent=2))
# print(type(data), len(data), type(data[0]), len(data[0]))
print(data[:1])
import sentencepiece as spm 
sp_ch = spm.SentencePieceProcessor()
sp_en = spm.SentencePieceProcessor()
sp_ch.Load("/home/priip06_1/lsx/transformer_pytorch/data/dataset/chn.model")
sp_en.Load("/home/priip06_1/lsx/transformer_pytorch/data/dataset/eng.model")
max_length = 0
for row in data:
    current_len = max(len(sp_en.EncodeAsIds(row[0])), len(sp_ch.EncodeAsIds(row[1])))#_str
    if current_len > max_length:
        #print(row)
        max_length = current_len

print(f"data 中单条数据最大长度：{max_length}")