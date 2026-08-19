import logging
import pandas as pd
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

logging.basicConfig(
    format="%(asctime)s : %(levelname)s : %(message)s",
    level=logging.INFO
)
INPUT_FILE = "data/ptt_data_tokenized.csv"
MODEL_OUTPUT = "doc2vec.model"

def load_corpus(file_path):
    """讀取斷詞資料並封裝成 TaggedDocument 格式"""
    print(f"正在讀取 {file_path}...")
    df = pd.read_csv(file_path)


    df["tokens"] = df["tokens"].fillna("")
    
    tagged_data = []
    for idx, text in enumerate(df["tokens"]):

        word_list = [w for w in text.split() if w.strip()]
        tagged_data.append(TaggedDocument(words=word_list, tags=[idx]))
        
    return df, tagged_data


def evaluate_model(model, df, test_idx=0):
    """
    模型驗證（Evaluation）：
    1. 自我檢驗（Self-Consistency）：檢查模型為某篇推論向量後，最像的能不能找回自己
    2. 相似文章推論：輸入一段新標題，找出語意最接近的 3 篇 PTT 標題
    """
    print("\n" + "=" * 50)
    print("🔍 開始評估 Doc2Vec 模型效果")
    print("=" * 50)

    # --- test 1：找回原文章測試 ---
    target_words = [w for w in str(df.iloc[test_idx]["tokens"]).split()]
    target_title = df.iloc[test_idx]["title"]

    # 讓模型將這串詞推論成向量
    inferred_vector = model.infer_vector(target_words)

    # 找出與該向量最相近的 Top 3 文件
    sims = model.dv.most_similar([inferred_vector], topn=3)

    print(f"\n【測試 1：自我檢驗】")
    print(f"原始標題 [{df.iloc[test_idx]['label']}]: {target_title}")
    print("模型推薦最相似的標題：")
    for doc_id, score in sims:
        print(f"  -> 相似度 {score:.4f} | [{df.iloc[doc_id]['label']}] {df.iloc[doc_id]['title']}")
    
     # --- test 2：自訂句子的語意相似度檢驗 ---

    test_sentence = "大谷翔平敲出第40發全壘打"
    test_words = ["大谷翔平", "敲出", "全壘打"]
    test_vec = model.infer_vector(test_words)
    sims_custom = model.dv.most_similar([test_vec], topn=3)
    
    print(f"\n【測試 2：自訂句子語意推論】")
    print(f"輸入測試句: '{test_sentence}'")
    for doc_id, score in sims_custom:
        print(f"  -> 相似度 {score:.4f} | [{df.iloc[doc_id]['label']}] {df.iloc[doc_id]['title']}")
    print("=" * 50 + "\n")

def main():
    # 1. 載入資料
    df, train_corpus = load_corpus(INPUT_FILE)
    print(f"總共載入 {len(train_corpus)} 篇標題進行訓練")
    # 2. 建立 Doc2Vec 模型
    # - vector_size: 向量維度（100 維是常用且合適的大小）
    # - min_count: 出現少於 __ 次的冷門錯字會被過濾
    # - epochs: 訓練輪數（通常 20 ~ 30 輪）
    # - dm=1: 使用 PV-DM 模式（會保留前後詞彙順序），dm=0 則為 PV-DBOW
    print("🚀 開始訓練 Doc2Vec 模型...")
    model = Doc2Vec(
        vector_size=200,
        min_count=3,
        epochs=30,
        dm=1,
        workers=4  # 多核心加速
    )
    # 3. 建立字彙表並訓練
    model.build_vocab(train_corpus)
    model.train(train_corpus, total_examples=model.corpus_count, epochs=model.epochs)
    # 4. 儲存模型
    model.save(MODEL_OUTPUT)
    print(f" Doc2Vec model training done: {MODEL_OUTPUT}")
    # 5. 驗證模型品質
    evaluate_model(model, df, test_idx=10)
    
if __name__ == "__main__":
        main()







