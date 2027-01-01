import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def set_random_seeds(seed=125):
    "固定 PyTorch、NumPy、Python 與 CUDA 隨機種子以確保實驗可重現"


# =====================================
# 階段一: 資料讀取
# =====================================
def load_dataset_from_csv(path_pattern="MIMIC_II_BloodPressureDataset/Samples/*.csv"):
    PPG_datas = []
    ABP_datas = []
    files = glob.glob(path_pattern)
    for name in tqdm(files, desc="Loading MIMIC II Patient Records"):
        raw_training_data = pd.read_csv(name, header=None).values
        PPG_datas.append(raw_training_data[0].reshape(-1))
        ABP_datas.append(raw_training_data[1].reshape(-1))
    return np.array(PPG_datas, dtype=object), np.array(ABP_datas, dtype=object)


# =====================================
# 前處理
# =====================================
def preprocess_pipeline(PPG_datas, ABP_datas, sample_freq=125, window_size=250, num_bins=10, batch_size=128):
    PPG_datas_filtered = [adaptive_kalman_filter(ppg) for ppg in tqdm(PPG_datas, desc="Filtering PPG")]
    ABP_datas_filtered = [adaptive_kalman_filter(abp) for abp in tqdm(ABP_datas, desc="Filtering ABP")]

    seq_features, SBP_data, DBP_data = generate_features(
        PPG_datas_filtered, ABP_datas_filtered, sample_freq=sample_freq, window_size=window_size
    )
    filtered_features, filtered_SBP, filtered_DBP = filter_data(seq_features, SBP_data, DBP_data)

    df = pd.DataFrame({"SBP": filtered_SBP, "DBP": filtered_DBP})
    stratify_labels = (
        pd.qcut(df["SBP"], q=num_bins, duplicates="drop", labels=False).astype(str)
        + "_"
        + pd.qcut(df["DBP"], q=num_bins, duplicates="drop", labels=False).astype(str)
    ).values

    X_train, X_temp, SBP_train, SBP_temp, DBP_train, DBP_temp, _, stratify_temp = train_test_split(
        filtered_features, filtered_SBP, filtered_DBP, stratify_labels,
        test_size=0.2, random_state=125, stratify=stratify_labels,
    )
    X_val, X_test, SBP_val, SBP_test, DBP_val, DBP_test = train_test_split(
        X_temp, SBP_temp, DBP_temp, test_size=0.5, random_state=125, stratify=stratify_temp,
    )

    num_channels = X_train.shape[2]
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, num_channels)).reshape(X_train.shape)
    X_val_scaled = scaler.transform(X_val.reshape(-1, num_channels)).reshape(X_val.shape)
    X_test_scaled = scaler.transform(X_test.reshape(-1, num_channels)).reshape(X_test.shape)

    train_loader = Data.DataLoader(BloodPressureDataset(X_train_scaled, SBP_train, DBP_train, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = Data.DataLoader(BloodPressureDataset(X_val_scaled, SBP_val, DBP_val, augment=False), batch_size=batch_size, shuffle=False)
    test_loader = Data.DataLoader(BloodPressureDataset(X_test_scaled, SBP_test, DBP_test, augment=False), batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, scaler, (SBP_val, DBP_val, SBP_test, DBP_test)


# =====================================
# 模型架構
# =====================================
def model_pipeline(x):
    # CASB: rFFT -> 頻譜遮罩與全域/局部權重 -> 通道注意力 -> irFFT + 殘差
    F_spec = torch.fft.rfft(x, dim=-1)
    mask = torch.sigmoid(mask_scale * (torch.abs(F_spec) ** 2 - threshold))
    Fenhanced = F_spec * Wglobal + (F_spec * mask) * Wlocal
    Fatt = channel_attention(torch.abs(Fenhanced).mean(dim=-1)).unsqueeze(-1) * Fenhanced
    x_casb = x + res_scale * torch.fft.irfft(Fatt, n=x.size(-1), dim=-1)

    # TimeDomainBackbone: 卷積下採樣 -> DCB(DynamicConv1D + SE) -> IMSF1/IMSF2 -> ConvNeXt1DBlock
    h_t = stem(x_casb)
    h_t = dcb(h_t)
    h_t = h_t + imsf1(h_t)
    h_t = imsf2(h_t)
    h_t = refine_blocks(h_t).transpose(1, 2)

    # TimeFreqBackbone: PPGSTFT(log |STFT|) -> Linear + PosEnc -> TransformerEncoder 堆疊
    stft_feat = stft(x_casb)
    h_f = input_projection(stft_feat) + positional_encoding[:, : stft_feat.size(1), :]
    for encoder_layer in encoder_layers:
        h_f = layer_norm(encoder_layer(h_f) + h_f)

    # CrossAttention: 雙向 MultiheadAttention + FFN -> 平均池化融合 -> MLP 回歸 [SBP, DBP]
    cnn_path = cnn_norm2(cnn_norm1(h_t + cnn_attn_out) + cnn_ffn(cnn_norm1(h_t + cnn_attn_out)))
    tf_path = tf_norm2(tf_norm1(h_f + tf_attn_out) + tf_ffn(tf_norm1(h_f + tf_attn_out)))
    fused = fusion_norm(cnn_path.mean(dim=1) + tf_path.mean(dim=1))
    return head(fused)


# =====================================
# 模型訓練
# =====================================
def train_pipeline(model, train_loader, val_loader, epochs=150, lr=0.001, max_lr=0.003, grad_clip=4.0, save_path="DualBranch_CrossAttn_FrontCASB_Model.pth"):
    model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = OneCycleLR(optimizer, max_lr=max_lr, steps_per_epoch=len(train_loader), epochs=epochs)
    criterion = nn.L1Loss()

    best_val_loss = float("inf")
    for epoch in range(epochs):
        # Train: 前向推論 -> L1Loss -> 反向傳播 -> grad_clip -> 更新權重
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

        # Validate: 推論驗證集並以最低 L1Loss 儲存最佳權重
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                val_loss += criterion(model(batch_X), batch_y).item()
        val_loss /= len(val_loader)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)

# =====================================
# 模型評估
# =====================================
def eval_pipeline(model, test_loader, SBP_test, DBP_test, result_dir, exp_tag, exp_label, plot_window_size=250):
    model.load_state_dict(torch.load(result_dir / f"{exp_tag}_Model.pth", map_location=DEVICE))
    model.eval()

    # 批次推論 -> SBP / DBP 預測序列
    sbp_pred, dbp_pred = [], []
    with torch.no_grad():
        for batch_X, _ in test_loader:
            outputs = model(batch_X.to(DEVICE)).cpu().numpy()
            sbp_pred.extend(outputs[:, 0])
            dbp_pred.extend(outputs[:, 1])
    sbp_pred, dbp_pred = np.array(sbp_pred), np.array(dbp_pred)

    # 指標計算 -> MAE、CC、AAMI (ME, MAE, SD)、BHS (<=5, <=10, <=15 mmHg 累積比例)
    for name, pred, true in [("SBP", sbp_pred, SBP_test), ("DBP", dbp_pred, DBP_test)]:
        mae = np.mean(np.abs(pred - true))
        cc = np.corrcoef(pred, true)[0, 1]
        me, sd = np.mean(pred - true), np.std(pred - true)
        bhs_5, bhs_10, bhs_15 = [np.mean(np.abs(pred - true) <= th) * 100 for th in (5, 10, 15)]

    # 視覺化輸出 -> 散佈迴歸圖、Bland-Altman 一致性圖、實際與預測對比圖、訓練/驗證 Loss 圖
    plot_scatter_with_regression(sbp_pred, SBP_test, "SBP", save_path=result_dir / f"SBP_Regression_{exp_tag}.png")
    plot_scatter_with_regression(dbp_pred, DBP_test, "DBP", save_path=result_dir / f"DBP_Regression_{exp_tag}.png")
    plot_bland_altman(sbp_pred, SBP_test, f"Bland-Altman Plot for SBP ({exp_label})", save_path=result_dir / f"SBP_Bland_Altman_{exp_tag}.png")
    plot_bland_altman(dbp_pred, DBP_test, f"Bland-Altman Plot for DBP ({exp_label})", save_path=result_dir / f"DBP_Bland_Altman_{exp_tag}.png")
    plot_predicted_vs_actual(sbp_pred, SBP_test, dbp_pred, DBP_test, window_size=plot_window_size, save_path=result_dir / f"Predicted_vs_Actual_{exp_tag}.png")
    plot_train_val_loss(trainer, label=exp_label, save_path=result_dir / f"Loss_{exp_tag}.png")