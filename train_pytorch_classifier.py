import os
import re
import joblib
import numpy as np
import pandas as pd
from gensim.models.doc2vec import Doc2Vec
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
# pyrefly: ignore [missing-import]
import jieba
# pyrefly: ignore [missing-import]
import jieba.posseg as pseg

# ==========================================
# 1. 基本設定
# ==========================================
TOKENIZED_FILE = "data/ptt_data_tokenized.csv"
DOC2VEC_MODEL_PATH = "doc2vec.model"
MODEL_SAVE_PATH = "classifier_pytorch.pth"
LABEL_ENCODER_PATH = "label_encoder.pkl"

STOP_POS = {"p", "c", "u", "d", "e", "w", "r", "y", "m", "q", "o", "t", "x"}
jieba.set_dictionary("dict.txt")

if os.path.exists("user_dict.txt"):
    jieba.load_userdict("user_dict.txt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"*** computing device: {device} ***")


# ==========================================
# 2. 定義 PyTorch 神經網路架構 (2層隱藏層: 256 -> 128 -> 輸出)
# ==========================================
class TextClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # 隱藏層 1 (input_dim -> 256)
        self.layer_1 = nn.Linear(input_dim, 256)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
        # 隱藏層 2 (256 -> 128)
        self.layer_2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        
        # 輸出層 (128 -> 看板數)
        self.output_layer = nn.Linear(128, output_dim)

    def forward(self, x):
        x = self.relu1(self.layer_1(x))
        x = self.dropout(x)
        x = self.relu2(self.layer_2(x))
        logits = self.output_layer(x)
        return logits


# ==========================================
# 3. 資料準備函式
# ==========================================
def prepare_data():
    print(f"正在載入 {TOKENIZED_FILE} 與 {DOC2VEC_MODEL_PATH}...")
    df = pd.read_csv(TOKENIZED_FILE, usecols=["label"])
    d2v_model = Doc2Vec.load(DOC2VEC_MODEL_PATH)
    
    # 1. 提取 Doc2Vec 特徵向量 X
    X = np.array([d2v_model.dv[i] for i in range(len(df))], dtype=np.float32)
    
    # 2. 標籤編碼 (看板文字轉 0, 1, 2)
    le = LabelEncoder()
    y = le.fit_transform(df["label"])
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"標籤對照: {dict(zip(le.classes_, range(len(le.classes_))))}")
    
    # 3. 劃分訓練集 80%、測試集 20%
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"資料切割完成: 訓練集 {len(X_train)} 筆，測試集 {len(X_test)} 筆")
    
    return X_train, X_test, y_train, y_test, d2v_model, le


# 精準停用詞
STOP_WORDS = {"的", "了", "在", "是", "我", "你", "他", "這", "那", "和", "與", "或", "等", "於", "也", "就", "都", "呢", "吧", "啊"}


def predict_sentence(text, d2v_model, model, le):
    model.eval()
    
    # 使用與 tokenizer.py 一致的純 jieba.lcut，避免 pseg 誤標為 'x' 導致句子被抹除
    words = jieba.lcut(text)
    valid_words = []
    for w in words:
        word = w.strip()
        if not word or word in STOP_WORDS or re.match(r"^[^\u4e00-\u9fa5a-zA-Z0-9]+$", word):
            continue
        valid_words.append(word)
        
    vec = d2v_model.infer_vector(valid_words)
    input_tensor = torch.from_numpy(vec).float().unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = np.argmax(probs)
        pred_label = le.inverse_transform([pred_idx])[0]

    print(f"\n 測試句子: 「{text}」")
    print(f"過濾後的標題: {' '.join(valid_words)}")
    print(f"預測看板: 【{pred_label}】")
    for label, prob in zip(le.classes_, probs):
        print(f"   - {label:<12}: {prob * 100:.2f}%")



# ==========================================
# 5. 主程式：訓練流程
# ==========================================
def main():
    if not os.path.exists(DOC2VEC_MODEL_PATH):
        print(f"找不到 Doc2Vec 模型: {DOC2VEC_MODEL_PATH}，請先訓練 Doc2Vec！")
        return

    # 1. 準備資料
    X_train, X_test, y_train, y_test, d2v_model, le = prepare_data()
    
    input_dim = d2v_model.vector_size
    num_classes = len(le.classes_)

    # 2. 建立 DataLoader
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
    test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test, dtype=torch.long))
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # 3. 初始化模型、損失函數、優化器
    model = TextClassifier(input_dim=input_dim, output_dim=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 4. 訓練迴圈 (Epochs)
    EPOCHS = 15
    print(f"\n 開始 PyTorch 模型訓練 (共 {EPOCHS} 輪)...")
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()               # 梯度歸零
            outputs = model(batch_x)            # 前向傳播
            loss = criterion(outputs, batch_y)  # 計算 Loss
            loss.backward()                     # 反向傳播
            optimizer.step()                    # 更新參數

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += batch_y.size(0)
            correct_train += (predicted == batch_y).sum().item()

        # 測試集評估
        model.eval()
        correct_test = 0
        total_test = 0
        with torch.no_grad():
            for test_x, test_y in test_loader:
                test_x, test_y = test_x.to(device), test_y.to(device)
                test_outputs = model(test_x)
                _, test_pred = torch.max(test_outputs.data, 1)
                total_test += test_y.size(0)
                correct_test += (test_pred == test_y).sum().item()

        train_acc = (correct_train / total_train) * 100
        test_acc = (correct_test / total_test) * 100
        avg_loss = total_loss / len(train_loader)
        
        print(f"Epoch [{epoch:02d}/{EPOCHS:02d}] | Loss: {avg_loss:.4f} | 訓練準確率: {train_acc:.2f}% | 測試準確率: {test_acc:.2f}%")

    # 5. 儲存模型權重
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\nPyTorch 分類模型已成功儲存至: {MODEL_SAVE_PATH}")

    # 6. 測試即時推論
    print("\n" + "=" * 50)
    print("推論測試")
    print("=" * 50)
    test_sentences = [
        "花蓮菁英盃籃球賽 銘傳男籃再闖冠軍戰",
        "米津玄師 驀然回首真人版 友情演奏",
        "寧可認賠也要退場？預售屋解約量恐連續"
    ]
    for s in test_sentences:
        predict_sentence(s, d2v_model, model, le)


if __name__ == "__main__":
    main()