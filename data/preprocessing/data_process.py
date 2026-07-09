import json

if __name__ == "__main__":
    files = ['train', 'dev', 'test']
    ch_path = '/home/priip06_1/lsx/transformer_pytorch/data/dataset/corpus.ch'
    en_path = '/home/priip06_1/lsx/transformer_pytorch/data/dataset/corpus.en'
    ch_lines = []
    en_lines = []

    for file in files:
        corpus = json.load(open('/home/priip06_1/lsx/transformer_pytorch/data/dataset/' + file + '.json', 'r', encoding="utf-8"))
        # 遍历语料中的每一项，提取英文和中文句子
        for item in corpus:
            en_lines.append(item[0] + '\n')  # 将英文句子添加到列表，并添加换行符
            ch_lines.append(item[1] + '\n')  # 将中文句子添加到列表，并添加换行符

    with open(ch_path, "w", encoding="utf-8") as fch:
        fch.writelines(ch_lines)

    with open(en_path, "w", encoding="utf-8") as fen:
        fen.writelines(en_lines)

    print("Lines of Chinese: ", len(ch_lines))#252777
    print("Lines of English: ", len(en_lines))#252777