E025 讀者 C：在 RTX 4080 SUPER（Windows）上用 QLoRA 訓練 Qwen3-14B-Base
======================================================================

資料夾內容
  train_14b.py          訓練程式（做法同 42，只換成 14B，步數跑完整）
  data/pool_AB_part1/2.parquet  外部資料 72,000 篇（拆成兩個檔）（42 的讀者 A＋B 兩份抽樣，指紋相同）
  data/official.parquet 官方 2,699 篇（只預測，不訓練）
  data/data_meta.json   類別順序、指紋

步驟（PowerShell，在這個資料夾裡）
 0. 先確認顯卡驅動：nvidia-smi   （要看到 RTX 4080 SUPER）
    關掉正在用顯卡的程式（例如 35B 的模型），否則記憶體不夠。
 1. 安裝 Python 3.11（python.org，安裝時勾 Add python.exe to PATH）
 2. 建立獨立環境（不會動到電腦其他地方）：
      py -3.11 -m venv venv
      .\venv\Scripts\activate
      pip install torch --index-url https://download.pytorch.org/whl/cu124
      pip install transformers peft bitsandbytes accelerate pandas pyarrow huggingface_hub
 3. 下載模型（約 30 GB）：
      hf download Qwen/Qwen3-14B-Base --local-dir qwen3-14b-base
    （舊版指令：huggingface-cli download Qwen/Qwen3-14B-Base --local-dir qwen3-14b-base）
 4. 迷你測試（約 10 分鐘，大部分是載入模型）：
      python train_14b.py --model qwen3-14b-base --smoke
    成功會印「讀者 C 完成：40/40 步」，並產生 reader_C_smoke\ 資料夾。
    請把整段畫面輸出貼給 Claude（尤其是 s/step 和 GPU 記憶體峰值）。
 5. 正式訓練（約 6 小時，最多 --hours 指定的時數，時間不夠會自動縮短步數）：
      python train_14b.py --model qwen3-14b-base --hours 6
    跑完會產生 reader_C\：adapter\、head.pt、official_logits.npy、done.json、train_log.csv

跑完要帶回來的：整個 reader_C\ 資料夾（幾百 MB），放到 Mac 的 outputs/qwen14_reader_e025/。
結束後可以刪掉：qwen3-14b-base\（30 GB）、venv\、reader_C_smoke\。
