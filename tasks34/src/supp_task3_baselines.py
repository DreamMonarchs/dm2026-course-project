"""Task 3 的补充基线：梯度提升树与 LSTM。

报告给分点要求“先给基线、再给主模型”，并期待看到循环网络与树模型的对照。
本脚本复用 task3_weather.py 的数据清洗与切窗函数，保证与主实验使用完全相同的
样本、完全相同的 80/20 时间划分，只是换模型：

1. HistGradientBoostingRegressor（sklearn 的梯度提升树，XGBoost 的开源等价物）
   作用在 130 维窗口摘要特征上，目标同样是残差 y(t+1) - CO2(t)。
2. 单层 LSTM 直接吃 12 x 21 的原始窗口（不做手工摘要），目标同样是残差。

结果写入 outputs/weather_extra_baselines.json，供报告表格引用。
"""

from __future__ import annotations

import json
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from common import ROOT, save_json
from task3_weather import WINDOW, load_weather, make_windows, regression_metrics

TEST_FRACTION = 0.2
LSTM_HIDDEN = 64
LSTM_EPOCHS = 40
LSTM_BATCH = 256
LSTM_LR = 1e-3
EARLY_STOP_PATIENCE = 6


def train_lstm(train_seq, train_resid, val_seq, val_resid, seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.LSTM(input_size=train_seq.shape[-1], hidden_size=LSTM_HIDDEN, batch_first=True),
        torch.nn.Linear(LSTM_HIDDEN, 1),
    )

    def forward(x):
        out, _ = model[0](x)
        return model[1](out[:, -1, :]).squeeze(-1)

    opt = torch.optim.Adam(model.parameters(), lr=LSTM_LR)
    loss_fn = torch.nn.MSELoss()
    xt = torch.from_numpy(train_seq).float()
    yt = torch.from_numpy(train_resid).float()
    xv = torch.from_numpy(val_seq).float()
    yv = torch.from_numpy(val_resid).float()

    best_val, best_state, bad_epochs, history = float("inf"), None, 0, []
    for epoch in range(1, LSTM_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), LSTM_BATCH):
            idx = perm[i : i + LSTM_BATCH]
            opt.zero_grad()
            loss = loss_fn(forward(xt[idx]), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_rmse = float(((forward(xv) - yv) ** 2).mean() ** 0.5)
        history.append(val_rmse)
        if val_rmse < best_val - 1e-5:
            best_val, bad_epochs = val_rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= EARLY_STOP_PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, forward, history, best_val


def main() -> None:
    t0 = time.time()
    df, co2_valid, gaps, _ = load_weather(ROOT / "data" / "weather.csv")
    X, y, last, target_dates, rows, _ = make_windows(df, co2_valid, gaps)

    numeric = [c for c in df.columns if c != "date"]
    values = df[numeric].to_numpy(dtype=float)
    seq = np.stack([values[t - WINDOW : t] for t in rows])  # (n, 12, 21)

    n = len(X)
    n_train = int((1.0 - TEST_FRACTION) * n)
    resid = y - last
    y_test, last_test = y[n_train:], last[n_train:]

    # ---------- 1) 梯度提升树 ----------
    scaler = StandardScaler().fit(X[:n_train])
    hgb = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    ).fit(scaler.transform(X[:n_train]), resid[:n_train])
    pred_hgb = last_test + hgb.predict(scaler.transform(X[n_train:]))
    m_hgb = regression_metrics(y_test, pred_hgb)
    m_hgb["n_iter"] = int(hgb.n_iter_)

    # ---------- 2) LSTM（原始 12x21 窗口输入）----------
    flat_mean = seq[:n_train].reshape(-1, seq.shape[-1]).mean(axis=0)
    flat_std = seq[:n_train].reshape(-1, seq.shape[-1]).std(axis=0) + 1e-8
    seq_std = (seq - flat_mean) / flat_std

    n_fit = int(0.9 * n_train)  # 训练段末尾 10% 作 early stopping 验证，保持时间顺序
    model, forward, history, best_val = train_lstm(
        seq_std[:n_fit].astype(np.float32),
        resid[:n_fit].astype(np.float32),
        seq_std[n_fit:n_train].astype(np.float32),
        resid[n_fit:n_train].astype(np.float32),
    )
    with torch.no_grad():
        pred_lstm_resid = forward(torch.from_numpy(seq_std[n_train:].astype(np.float32))).numpy()
    pred_lstm = last_test + pred_lstm_resid
    m_lstm = regression_metrics(y_test, pred_lstm)
    m_lstm["early_stop_val_rmse"] = float(best_val)
    m_lstm["epochs_run"] = len(history)

    out = {
        "protocol": "same cleaned windows and same chronological 80/20 split as weather_results.json",
        "test_size": int(n - n_train),
        "HistGB": m_hgb,
        "LSTM": m_lstm,
        "elu_seconds": round(time.time() - t0, 1),
    }
    save_json(out, ROOT / "outputs" / "weather_extra_baselines.json")

    # 把两个基线的逐点预测也存下来，方便报告画图
    np.savez(
        ROOT / "outputs" / "weather_extra_predictions.npz",
        target_date=np.array(target_dates[n_train:], dtype="datetime64[ns]"),
        actual=y_test,
        persistence=last_test,
        histgb=pred_hgb,
        lstm=pred_lstm,
    )

    print(json.dumps({k: out[k] for k in ("test_size", "HistGB", "LSTM", "elu_seconds")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
