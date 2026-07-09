import sentencepiece as spm

def train(input_file,vocab_size,model_name,model_type,character_coverage):
    input_arguments=(
        '--input=%s ' \
        '--model_prefix=%s ' \
        '--vocab_size=%s ' \
        '--model_type=%s ' \
        '--character_coverage=%s ' \
        '--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3'
    )
    cmd =input_arguments%(input_file,model_name,vocab_size,model_type,character_coverage)
    spm.SentencePieceTrainer.Train(cmd)

def run():
    # ==== 英文分词器配置 ====
    en_input = '/home/priip06_1/lsx/transformer_pytorch/data/dataset/corpus.en'
    en_vocab_size = 32000             # 词表大小
    en_model_name = '/home/priip06_1/lsx/transformer_pytorch/data/dataset/eng'
    en_model_type = 'bpe'
    en_character_coverage = 1.0        # 英文字符集小 → 用 1.0

    train(en_input, en_vocab_size, en_model_name, en_model_type, en_character_coverage)

    # ==== 中文分词器配置 ====
    ch_input = '/home/priip06_1/lsx/transformer_pytorch/data/dataset/corpus.ch'
    ch_vocab_size = 32000
    ch_model_name = '/home/priip06_1/lsx/transformer_pytorch/data/dataset/chn'
    ch_model_type = 'bpe'
    ch_character_coverage = 0.9995    # 中文推荐 0.9995，极少数冷僻字会映射为 <unk>

    train(ch_input, ch_vocab_size, ch_model_name, ch_model_type, ch_character_coverage)

if __name__ == "__main__":
    run()